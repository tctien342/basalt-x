/**
 * The benchmark: four fixed prompts against the loaded model, one pass, the same payloads as the earlier console
 * (and tools/bench.sh), so figures stay comparable. The order is fixed: the drafter carries state across requests.
 * The run lives outside React so that it goes on while the operator looks at another page.
 */
import { api, type Api } from "@/api/client"
import { isNum } from "@/lib/format"
import { message } from "./copy"

export const ORDER = ["conv", "struct", "prose", "prefill"] as const
export type Fixture = (typeof ORDER)[number]

export const FIXTURES: Record<Fixture, { label: string; about: string }> = {
  conv: { label: "Conversation", about: "Explains two database trees, up to 1,200 tokens" },
  struct: { label: "Structured JSON", about: "Writes a list of 200 objects, up to 8,192 tokens" },
  prose: { label: "Prose", about: "Writes an essay, up to 1,200 tokens" },
  prefill: { label: "Prompt reading", about: "Reads a document of about 17,000 tokens" },
}

const PROMPTS = {
  conv: "Explain how a B-tree differs from an LSM tree, with a worked example of each. About 600 words.",
  struct: 'Output a JSON array of 200 objects, no prose, no fence. Keys in order: "id" (1..200), "name" ("item_"+id), "category" (cycle alpha,beta,gamma,delta), "value" (id*7), "active" (true if id even), "tags" (["t1","t2"]). Start with [ end with ].',
  prose: "Write an essay on the Odyssey.",
}
const PARAMS: Record<keyof typeof PROMPTS, [maxTokens: number, temperature: number]> = { conv: [1200, 0.6], struct: [8192, 0], prose: [1200, 0.6] }

/** The document to read: seeded made-up service entries, the same text on every machine. */
export function filler(chars = 32_700): string {
  let a = 20260910
  const rnd = () => {
    a |= 0; a = (a + 0x6d2b79f5) | 0
    let t = Math.imul(a ^ (a >>> 15), 1 | a)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
  const pick = (l: string[]) => l[Math.floor(rnd() * l.length)]
  const syl = ["ba", "ko", "ne", "tri", "su", "mx", "dh", "ra", "qu", "li", "vo", "ze", "pro", "net", "sync", "dat", "mon", "gw", "ssl", "rpc", "ftp", "smt", "ldap", "ntp", "x11"]
  const words = ["service", "gateway", "remote", "control", "protocol", "server", "agent", "daemon", "transfer", "session", "monitor", "relay", "name", "mail", "port", "bridge", "access", "message", "registry", "channel"]
  let out = ""
  while (out.length < chars) {
    let name = ""
    for (let i = 0, n = 3 + Math.floor(rnd() * 3); i < n; i++) name += pick(syl)
    const port = 1 + Math.floor(rnd() * 65535), proto = rnd() < 0.5 ? "tcp" : "udp"
    out += `${name}\t\t${port}/${proto}\t\t# ${pick(words)}${rnd() < 0.5 ? " " + pick(words) : ""}\n`
  }
  return out.slice(0, chars)
}

export function body(id: Fixture, model: string, nonce: number) {
  const [content, max_tokens, temperature] = id === "prefill"
    ? [`Document ${nonce}:\n${filler()}\n\nIn one sentence, what is this document?`, 32, 0] // the nonce defeats the prompt cache
    : [PROMPTS[id], ...PARAMS[id]]
  return { model, messages: [{ role: "user" as const, content }], max_tokens, temperature, chat_template_kwargs: { enable_thinking: false } }
}

export interface Row {
  tps: number
  /** Tokens written, or read for the prompt row. */
  n: number
  /** Worked out from the wall clock because the server sent no timings. */
  est: boolean
  /** Drafts accepted, percent, and tokens per step. */
  acc?: number | null
  len?: number | null
}

interface Answer {
  timings?: { predicted_n?: number; predicted_per_second?: number; prompt_n?: number; prompt_per_second?: number; draft_n?: number; draft_n_accepted?: number } | null
  usage?: { completion_tokens?: number; prompt_tokens?: number } | null
}

/** One answer's figures: the server's timings per field, else usage over the wall clock. */
export function figures(id: Fixture, answer: Answer | null | undefined, wallMs: number): Row | null {
  const t = answer?.timings ?? {}, u = answer?.usage ?? {}, ok = (v: unknown): v is number => isNum(v) && v > 0, s = wallMs / 1000
  const n = ok(t.predicted_n) ? t.predicted_n : u.completion_tokens ?? 0
  const read = ok(t.prompt_n) ? t.prompt_n : u.prompt_tokens ?? 0
  if (!n && !read) return null
  const [count, rate] = id === "prefill" ? [read, t.prompt_per_second] : [n, t.predicted_per_second]
  const row: Row = { tps: ok(rate) ? rate : s > 0 ? count / s : 0, n: count, est: !ok(rate) }
  if (id !== "prefill") {
    const offered = t.draft_n ?? 0, accepted = t.draft_n_accepted ?? 0, drafted = offered > 0 && n > accepted
    row.acc = drafted ? (100 * accepted) / offered : null
    row.len = drafted ? n / (n - accepted) : null
  }
  return row
}

export interface Rig { model: string; gpu: string; cpu: string; build: string }
export interface Result extends Rig {
  rows: Record<Fixture, Row>
  at: number
  /** Other requests ran at the same time: not to be compared with a quiet run. */
  shared?: boolean
}
export type Step = { state: "waiting" } | { state: "running"; since: number } | { state: "done"; row: Row }
export interface BenchState {
  running: boolean
  steps: Record<Fixture, Step> | null
  /** Why the last run ended without a result. */
  note: string
  last: Result | null
  previous: Result | null
}

/** The same key as the earlier console, kept for this browser tab. */
const LAST = "basalt.bench", PREVIOUS = "basalt.bench.previous"
const load = (key: string): Result | null => {
  try {
    const r = JSON.parse(sessionStorage.getItem(key) ?? "null") as Result | null
    return r && ORDER.every((id) => r.rows?.[id]) ? r : null
  } catch { return null }
}
const store = (key: string, r: Result | null) => { try { if (r) sessionStorage.setItem(key, JSON.stringify(r)) } catch { /* private mode */ } }
const waiting = () => Object.fromEntries(ORDER.map((id) => [id, { state: "waiting" }])) as Record<Fixture, Step>

export function createBench(client: Api) {
  let state: BenchState = { running: false, steps: null, note: "", last: load(LAST), previous: load(PREVIOUS) }
  let abort: AbortController | null = null, shared = false
  const listeners = new Set<() => void>()
  const set = (v: Partial<BenchState>) => { state = { ...state, ...v }; for (const f of listeners) f() }

  async function start(rig: Rig, busy: boolean): Promise<void> {
    if (state.running) return
    const own = (abort = new AbortController()), rows = {} as Record<Fixture, Row>
    let steps = waiting()
    shared = busy
    set({ running: true, steps, note: "" })
    try {
      for (const id of ORDER) {
        const since = performance.now()
        set({ steps: (steps = { ...steps, [id]: { state: "running", since } }) })
        const answer = (await client.chat.completions(body(id, rig.model, Date.now()), own.signal)) as Answer
        if (own.signal.aborted) return
        const row = figures(id, answer, performance.now() - since)
        if (!row) throw new Error("the answer was empty")
        rows[id] = row
        set({ steps: (steps = { ...steps, [id]: { state: "done", row } }) })
      }
    } catch (e) {
      if (!own.signal.aborted) set({ running: false, steps: null, note: `The benchmark stopped: ${message(e)}` })
      return
    }
    const result: Result = { ...rig, rows, at: Date.now(), ...(shared ? { shared } : {}) }
    const previous = state.last
    store(PREVIOUS, previous); store(LAST, result)
    set({ running: false, steps: null, last: result, previous })
  }

  return {
    start,
    cancel() { if (!state.running) return; abort?.abort(); set({ running: false, steps: null, note: "Cancelled. Nothing was saved." }) },
    /** Another request was seen while running. */
    noteTraffic() { shared = true },
    snapshot: () => state,
    subscribe(f: () => void) { listeners.add(f); return () => void listeners.delete(f) },
  }
}

export const bench = createBench(api)
