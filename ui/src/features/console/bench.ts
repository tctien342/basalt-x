/**
 * The bench rig's pure math (plan Task 8): the four fixtures of ~/tools/bench.sh
 * as payloads, the seeded prefill filler, bench.sh's report() figures and the
 * per-response timings. Ported from serve/web/bench.js and pinned by
 * test_web_bench.cjs's assertions in bench.test.ts. No React, no DOM beyond
 * the sessionStorage result store.
 */

export const BENCH_ORDER = ["conv", "struct", "prose", "prefill"] as const
export type BenchFixture = (typeof BENCH_ORDER)[number]

export const BENCH_PROMPTS: Record<Exclude<BenchFixture, "prefill">, string> = {
  conv: "Explain how a B-tree differs from an LSM tree, with a worked example of each. About 600 words.",
  struct:
    'Output a JSON array of 200 objects, no prose, no fence. Keys in order: "id" (1..200), "name" ("item_"+id), "category" (cycle alpha,beta,gamma,delta), "value" (id*7), "active" (true if id even), "tags" (["t1","t2"]). Start with [ end with ].',
  prose: "Write an essay on the Odyssey.",
}

export const BENCH_PARAMS: Record<Exclude<BenchFixture, "prefill">, [number, number]> = {
  conv: [1200, 0.6],
  struct: [8192, 0],
  prose: [1200, 0.6],
}

/** ~16.7k Qwen tokens, the size bench.sh reads from /etc/services. */
export const BENCH_FILLER_CHARS = 32700

export interface BenchPayload {
  model: string
  messages: { role: "user"; content: string }[]
  max_tokens: number
  temperature: number
  chat_template_kwargs: { enable_thinking: false }
}

export const benchPayload = (id: Exclude<BenchFixture, "prefill">, model: string): BenchPayload => ({
  model,
  messages: [{ role: "user", content: BENCH_PROMPTS[id] }],
  max_tokens: BENCH_PARAMS[id][0],
  temperature: BENCH_PARAMS[id][1],
  chat_template_kwargs: { enable_thinking: false },
})

/**
 * The prefill filler: bench.sh repeats /etc/services (about 2.4 characters a
 * token, 16.7k tokens for 40k characters), which a browser cannot read. This
 * is a seeded stand-in of the same shape (names, port/proto, a short comment),
 * the same text on every machine.
 */
export function benchFiller(chars: number = BENCH_FILLER_CHARS): string {
  let a = 20260910
  const rnd = (): number => {
    a |= 0
    a = (a + 0x6d2b79f5) | 0
    let x = Math.imul(a ^ (a >>> 15), 1 | a)
    x = (x + Math.imul(x ^ (x >>> 7), 61 | x)) ^ x
    return ((x ^ (x >>> 14)) >>> 0) / 4294967296
  }
  const pick = (l: string[]) => l[Math.floor(rnd() * l.length)]
  const syl = ["ba", "ko", "ne", "tri", "su", "mx", "dh", "ra", "qu", "li", "vo", "ze", "pro", "net", "sync", "dat", "mon", "gw", "ssl", "rpc", "ftp", "smt", "ldap", "ntp", "x11"]
  const words = ["service", "gateway", "remote", "control", "protocol", "server", "agent", "daemon", "transfer", "session", "monitor", "relay", "name", "mail", "port", "bridge", "access", "message", "registry", "channel"]
  let out = ""
  while (out.length < chars) {
    let name = ""
    for (let i = 0, n = 3 + Math.floor(rnd() * 3); i < n; i++) name += pick(syl)
    const port = 1 + Math.floor(rnd() * 65535)
    const proto = rnd() < 0.5 ? "tcp" : "udp"
    out += `${name}\t\t${port}/${proto}\t\t# ${pick(words)}${rnd() < 0.5 ? " " + pick(words) : ""}\n`
  }
  return out.slice(0, chars)
}

export const benchPrefillPayload = (model: string, nonce: number): BenchPayload => ({
  model,
  messages: [
    {
      role: "user",
      content: `Document ${nonce}:\n` + benchFiller() + "\n\nIn one sentence, what is this document?",
    },
  ],
  max_tokens: 32,
  temperature: 0,
  chat_template_kwargs: { enable_thinking: false },
})

export const benchBody = (id: BenchFixture, model: string, nonce: number): BenchPayload =>
  id === "prefill" ? benchPrefillPayload(model, nonce) : benchPayload(id, model)

export interface BenchSpec {
  /** Accepted drafts over offered, percent. */
  acc: number
  /** len = n / (n - accepted): tokens per verify pass. Omitted without draft counters. */
  len: number
}

/** bench.sh report(): acceptance alone misleads, so len rides along. */
export function benchSpec(n: number, draftN: number, accepted: number): BenchSpec | null {
  if (!(draftN > 0) || !(n > accepted)) return null
  return { acc: (100 * accepted) / draftN, len: n / (n - accepted) }
}

export interface BenchTimingsBlock {
  predicted_n?: number | null
  predicted_per_second?: number | null
  prompt_n?: number | null
  prompt_per_second?: number | null
  draft_n?: number | null
  draft_n_accepted?: number | null
}

export interface BenchUsage {
  completion_tokens?: number | null
  prompt_tokens?: number | null
}

/** One /v1/chat/completions answer as the bench reads it. */
export interface BenchChatResponse {
  timings?: BenchTimingsBlock | null
  usage?: BenchUsage | null
}

export interface BenchTimings {
  n: number
  tps: number
  promptN: number
  promptTps: number
  draftN: number
  accepted: number
  spec: BenchSpec | null
  /** True when a field fell back to usage over the wall clock. */
  est: boolean
}

/**
 * One response's figures: the server's `timings` when it has them, per field;
 * else usage over the wall clock (estimated).
 */
export function benchTimings(resp: BenchChatResponse | null | undefined, wallMs: number): BenchTimings | null {
  const bl = (resp?.timings ?? {}) as BenchTimingsBlock
  const u = (resp?.usage ?? {}) as BenchUsage
  const ok = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v) && v > 0
  const sec = wallMs / 1000
  let est = false
  const take = (v: unknown, fb: number): number => {
    if (ok(v)) return v
    est = true
    return fb
  }
  const n = ok(bl.predicted_n) ? bl.predicted_n : ok(u.completion_tokens) ? u.completion_tokens : 0
  const promptN = ok(bl.prompt_n) ? bl.prompt_n : ok(u.prompt_tokens) ? u.prompt_tokens : 0
  if (!n && !promptN) return null
  const tps = take(bl.predicted_per_second, n && sec > 0 ? n / sec : 0)
  const promptTps = take(bl.prompt_per_second, promptN && sec > 0 ? promptN / sec : 0)
  const dn = ok(bl.draft_n) ? bl.draft_n : 0
  const da = typeof bl.draft_n_accepted === "number" ? bl.draft_n_accepted : 0
  return { n, tps, promptN, promptTps, draftN: dn, accepted: da, spec: benchSpec(n, dn, da), est: est || !resp?.timings }
}

export interface BenchRow {
  tps: number
  n: number
  est: boolean
  /** Generation rows only: draft acceptance + len from benchSpec. */
  acc?: number | null
  len?: number | null
}

/** What a fixture keeps: generation rows read decode, prefill reads the prompt rate. */
export function benchRow(id: BenchFixture, T: BenchTimings): BenchRow {
  return id === "prefill"
    ? { tps: T.promptTps, n: T.promptN, est: T.est }
    : { tps: T.tps, n: T.n, acc: T.spec ? T.spec.acc : null, len: T.spec ? T.spec.len : null, est: T.est }
}

/** A finished pass: the card's figures plus when it ran. */
export interface BenchResult {
  model: string
  gpu: string
  cpu: string
  build: string
  rows: Record<BenchFixture, BenchRow>
  at: number
}

export const BENCH_STORAGE_KEY = "basalt.bench"

export function saveBenchResult(result: BenchResult): void {
  try {
    sessionStorage.setItem(BENCH_STORAGE_KEY, JSON.stringify(result))
  } catch {
    /* private mode: the card still shows */
  }
}

export function readBenchResult(): BenchResult | null {
  try {
    const raw = sessionStorage.getItem(BENCH_STORAGE_KEY)
    return raw ? (JSON.parse(raw) as BenchResult) : null
  } catch {
    return null
  }
}

/** en-US figures with a fixed fraction count; missing reads as a dash. */
export const benchFmt = (v: number | null | undefined, d = 0): string =>
  v == null ? "-" : v.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d })