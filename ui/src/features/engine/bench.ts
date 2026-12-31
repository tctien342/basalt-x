/**
 * The benchmark: four fixed prompts, one pass for each chosen alias, the same payloads as the earlier console
 * (and tools/bench.sh), so figures stay comparable. The order is fixed: the drafter carries state across requests.
 * A few tokens nobody measures go before each alias, so that loading its adapters is not in its figures.
 * With several requests at once each prompt is sent that many times together, and its figure is what they wrote or read as one.
 * The run lives outside React so that it goes on while the operator looks at another page; the server keeps the results.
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
  /** The mean speed of one request, when several ran at once. */
  each?: number
}

interface Answer {
  timings?: { predicted_n?: number; predicted_per_second?: number; predicted_ms?: number; prompt_n?: number; prompt_ms?: number; prompt_per_second?: number; draft_n?: number; draft_n_accepted?: number } | null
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

/** Several answers as one: all tokens over the time from the first request's first token (reading: its first piece) to the last one's end. `end`: when each came, on the clock of `since`. */
export function together(id: Fixture, got: { answer: Answer; end: number }[], since: number): Row | null {
  const rows = got.map((g) => figures(id, g.answer, g.end - since))
  if (rows.some((r) => !r)) return null
  const each = rows as Row[], n = each.reduce((s, r) => s + r.n, 0), t = got.map((g) => g.answer.timings ?? {}), known = t.every((x) => isNum(x.predicted_ms) && (id !== "prefill" || isNum(x.prompt_ms)))
  const ends = got.map((g, i) => (known && id === "prefill" ? g.end - t[i].predicted_ms! : g.end)), from = known ? Math.min(...ends.map((e, i) => e - (id === "prefill" ? t[i].prompt_ms! : t[i].predicted_ms!))) : since
  const s = (Math.max(...ends) - from) / 1000, sum = (k: "draft_n" | "draft_n_accepted") => t.reduce((a, x) => a + (x[k] ?? 0), 0)
  const row: Row = { tps: s > 0 ? n / s : 0, n, est: !known, each: each.reduce((a, r) => a + r.tps, 0) / each.length }
  if (id !== "prefill") {
    const offered = sum("draft_n"), accepted = sum("draft_n_accepted"), drafted = offered > 0 && n > accepted
    row.acc = drafted ? (100 * accepted) / offered : null
    row.len = drafted ? n / (n - accepted) : null
  }
  return row
}

/** Loads what the alias needs before the clock matters. */
export const warmUp = (model: string) => ({ model, messages: [{ role: "user" as const, content: "Say: ready." }], max_tokens: 4, temperature: 0, chat_template_kwargs: { enable_thinking: false } })

export interface Rig { model: string; gpu: string; cpu: string; build: string }
export interface Result extends Rig {
  /** The server's number for it; absent when it could not be kept. */
  id?: number
  /** What was set for the alias when it was measured (`setupOf`). */
  setup: string[]
  /** What of the engine's own settings made it fast (`speedupsOf`); absent in runs from before 2026-12-31. */
  speedups?: string[]
  rows: Record<Fixture, Row>
  /** Seconds, as the server tells time. */
  at: number
  /** The model file, which the server adds; absent in runs from before 2026-12-28. */
  pack?: string
  /** That file's bytes, and the model it is of. */
  size?: number
  base?: string
  /** Other requests ran at the same time: not to be compared with a quiet run. */
  shared?: boolean
  /** Requests at once; absent in runs from before 2026-12-29: 1. */
  parallel?: number
}
export const PARALLEL = [1, 2, 4] as const
export const atOnce = (r: Result) => r.parallel ?? 1
export interface Plan { model: string; setup: string[]; speedups?: string[] }
export type Step = { state: "waiting" } | { state: "running"; since: number } | { state: "done"; row: Row }
export interface BenchState {
  running: boolean
  /** The aliases of this run and which one is at work. */
  plans: Plan[]
  /** Requests at once. */
  parallel: number
  at: number
  steps: Record<Fixture, Step> | null
  /** Why the last run ended early, or what went wrong with a result. */
  note: string
  /** Every kept run, the newest first; null until the server answered. */
  runs: Result[] | null
  /** Why the past runs cannot be shown. */
  runsError: string
}

const waiting = () => Object.fromEntries(ORDER.map((id) => [id, { state: "waiting" }])) as Record<Fixture, Step>
const complete = (r: Result) => ORDER.every((id) => isNum(r.rows?.[id]?.tps))

/** The run of the same alias on the same pack, with as many requests at once, before this one. */
export const before = (runs: readonly Result[], r: Result): Result | undefined => runs.slice(runs.indexOf(r) + 1).find((x) => x.model === r.model && x.pack === r.pack && atOnce(x) === atOnce(r))
/** The newest run of each alias on each pack with each number of requests at once, the fastest conversation first. */
export function newest(runs: readonly Result[]): Result[] {
  const seen = new Set<string>()
  const key = (r: Result) => `${r.model} ${r.pack ?? ""} ${atOnce(r)}`
  return runs.filter((r) => !seen.has(key(r)) && seen.add(key(r))).sort((a, b) => b.rows.conv.tps - a.rows.conv.tps)
}
/** The highest figure of each prompt: the full length of its bars. */
export const highest = (runs: readonly Result[]) => Object.fromEntries(ORDER.map((id) => [id, Math.max(1, ...runs.map((r) => r.rows[id].tps))])) as Record<Fixture, number>

export function createBench(client: Api) {
  let state: BenchState = { running: false, plans: [], parallel: 1, at: 0, steps: null, note: "", runs: null, runsError: "" }
  let abort: AbortController | null = null, shared = false
  const listeners = new Set<() => void>()
  const set = (v: Partial<BenchState>) => { state = { ...state, ...v }; for (const f of listeners) f() }

  /** Results that the server could not keep stay in the list until the page is reloaded. */
  async function load(): Promise<void> {
    try {
      const got = (await client.benchmarks.list()) as { available?: boolean; runs?: Result[] }
      const own = (state.runs ?? []).filter((r) => r.id === undefined)
      set({ runs: [...own, ...(got.runs ?? []).filter(complete)].sort((a, b) => b.at - a.at), runsError: got.available ? "" : "This server keeps no results: they are gone when the page is reloaded." })
    } catch (e) { set({ runsError: `The past runs could not be read: ${message(e)}` }) }
  }

  async function keep(result: Result): Promise<void> {
    const { at: _, ...run } = result
    let kept = result
    try { kept = (await client.benchmarks.save(run)) as Result } catch (e) { set({ note: `The result of ${result.model} was not saved; it is gone when the page is reloaded: ${message(e)}` }) }
    set({ runs: [kept, ...(state.runs ?? [])] })
  }

  async function start(rig: Omit<Rig, "model">, plans: Plan[], busy: boolean, parallel = 1): Promise<void> {
    if (state.running || !plans.length) return
    const own = (abort = new AbortController()), ask = (b: object, signal = own.signal) => client.chat.completions(b as Parameters<Api["chat"]["completions"]>[0], signal) as Promise<Answer>
    set({ running: true, plans, parallel, at: 0, steps: waiting(), note: "" })
    for (const [at, plan] of plans.entries()) {
      const rows = {} as Record<Fixture, Row>
      let steps = waiting()
      shared = busy
      set({ at, steps })
      try {
        await ask(warmUp(plan.model))
        for (const id of ORDER) {
          if (own.signal.aborted) return
          const since = performance.now()
          set({ steps: (steps = { ...steps, [id]: { state: "running", since } }) })
          // one that fails takes the others of its step along
          const group = new AbortController(), nonce = Date.now()
          const got = await Promise.all(Array.from({ length: parallel }, (_, i) => ask(body(id, plan.model, nonce + i), AbortSignal.any([own.signal, group.signal])).then((answer) => ({ answer, end: performance.now() }))))
            .catch((e) => { group.abort(); throw e })
          const row = parallel > 1 ? together(id, got, since) : figures(id, got[0].answer, got[0].end - since)
          if (own.signal.aborted) return
          if (!row) throw new Error("the answer was empty")
          rows[id] = row
          set({ steps: (steps = { ...steps, [id]: { state: "done", row } }) })
        }
      } catch (e) {
        if (!own.signal.aborted) set({ running: false, steps: null, note: `The benchmark stopped at ${plan.model}: ${message(e)}` })
        return
      }
      await keep({ ...rig, ...plan, rows, at: Date.now() / 1000, shared, ...(parallel > 1 && { parallel }) })
      if (own.signal.aborted) return
    }
    set({ running: false, steps: null })
  }

  return {
    start,
    load,
    cancel() {
      if (!state.running) return
      abort?.abort()
      set({ running: false, steps: null, note: state.at ? "Cancelled. The aliases that were finished are in the list." : "Cancelled. Nothing was saved." })
    },
    async remove(r: Result): Promise<void> {
      if (r.id !== undefined) await client.benchmarks.remove(r.id)
      set({ runs: (state.runs ?? []).filter((x) => x !== r && (r.id === undefined || x.id !== r.id)) })
    },
    /** Another request was seen while running. */
    noteTraffic() { shared = true },
    snapshot: () => state,
    subscribe(f: () => void) { listeners.add(f); return () => void listeners.delete(f) },
  }
}

export const bench = createBench(api)
