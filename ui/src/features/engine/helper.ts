/** The server's shapes (serve/api/helper.py) and how the helper and its jobs are said in words. No React. */
import { ago, int } from "@/lib/format"

export const HELPER = "@helper"
/** A second server of its own, that only reviews what is to be trained. */
export const ADVISOR = "@advisor", ADVISES = "train-advisor"
export interface Endpoint {
  url: string; model: string; calls: number; key: boolean; public: boolean; thinking: boolean | null; temperature: number | null
  top_p: number | null; top_k: number | null; max_tokens: number | null; seconds: number; away?: boolean
}
/** `choice`: null (as before), HELPER, ADVISOR or an alias. `now`: who does it at present, null: `plain`, or nobody. `outside` false: only an alias can. `own`: what the job says itself
 *  to whoever does it (effort, temperature, max_tokens). `quick`: one token is read, only `deciders` can. The last four are absent from older servers. */
export interface Job { key: string; label: string; does: string; outside?: boolean; own?: string[]; quick?: boolean; plain?: string; choice: string | null; default: string | null; now: string | null; trouble: { at: number; why: string } | null; last?: { at: number; by: string } | null }
/** `advisor`: absent from servers before it had an endpoint of its own. */
export interface HelperState { helper: Endpoint | null; advisor?: Endpoint | null; away: boolean; jobs: Job[]; aliases: string[]; deciders?: string[] }
export interface Look { url: string; models: { id: string; owner: string; refused: boolean }[]; slots: number | null; calls: number; public: boolean; switch: boolean | null }
export interface Tried { seconds: number; tok_s: number | null; thought: boolean | null; problem: string | null }

export const place = (url: string) => url.replace(/^https?:\/\//, "").replace(/\/v1$/, "")
export const helperText = (h: Endpoint) => `${h.model} at ${place(h.url)}`

/** Who does a job now: "nemotron at 192.168.1.20:8080", "qwen". */
export const doer = (s: HelperState, j: Job) => (j.now === HELPER && s.helper ? helperText(s.helper) : j.now === ADVISOR && s.advisor ? helperText(s.advisor) : j.now ?? (j.plain || "nobody"))

/** "Notes: nightly dream" -> "Notes", "Nightly dream". */
export const areaOf = (j: Job) => j.label.split(": ")[0]
export const nameOf = (j: Job) => j.label.slice(areaOf(j).length + 2).replace(/^\w+(?!\w*\()/, (w) => w[0].toUpperCase() + w.slice(1)) || j.label
/** What an alias does not bring along to this job, null: all of it holds. */
export const ownText = (j: Job): string | null =>
  j.quick ? "One quick decision: an alias brings its adapters and experts, nothing else." : j.own?.includes("effort") ? "A reply waits for it, so it never thinks and keeps it short." : j.own?.length ? "Always with a low temperature." : null

/** Why the helper did not do the last call of a job, null when all is well. */
export function troubleText(j: Job, now?: number): string | null {
  return (j.choice === HELPER || j.choice === ADVISOR) && j.trouble ? `${j.default ?? "The plain way"} did it ${ago(j.trouble.at, now)}: ${j.trouble.why}` : null
}

/** When a job last had a reply, and from whom: a choice alone does not show that it is used. Null from an older server. */
export function lastText(j: Job, now?: number): string | null {
  return j.last === undefined ? null : j.last ? `Last done ${ago(j.last.at, now)} by ${j.last.by === HELPER ? "the helper" : j.last.by === ADVISOR ? "the advisor" : j.last.by}` : "Not needed since the engine started"
}

export function tryText(t: Tried): string {
  const speed = t.tok_s ? `, ${int(t.tok_s)} tokens a second` : "", thought = t.thought === null ? "" : t.thought ? " It thought first." : " It did not think first."
  return t.problem ? `Not usable as it is: ${t.problem}. ${t.seconds} s${speed}.` : `It works: ${t.seconds} s${speed}.${thought}`
}

export type Fields = Record<"url" | "key" | "model" | "calls" | "thinking" | "temperature" | "top_p" | "top_k" | "max_tokens" | "seconds", string>
/** The number fields: least, most, whole numbers only. Empty is allowed but for calls and seconds. */
export const NUMBERS = { calls: [1, 16, true], temperature: [0, 2, false], top_p: [0, 1, false], top_k: [0, 1000, true], max_tokens: [100, 100_000, true], seconds: [5, 3600, true] } as const
type Num = keyof typeof NUMBERS

export function fieldsOf(h: Endpoint | null): Fields {
  const text = (v: unknown) => (v === null || v === undefined ? "" : String(v))
  return { url: h?.url ?? "", key: "", model: h?.model ?? "", calls: text(h?.calls ?? 2), thinking: text(h?.thinking), temperature: text(h?.temperature), top_p: text(h?.top_p), top_k: text(h?.top_k), max_tokens: text(h?.max_tokens), seconds: text(h?.seconds ?? 600) }
}
const number = (raw: string) => Number(raw.replace(",", "."))
/** What is wrong with a number field, by field. */
export function wrongNumbers(f: Fields): Partial<Record<Num, string>> {
  const out: Partial<Record<Num, string>> = {}
  for (const [k, [least, most, whole]] of Object.entries(NUMBERS) as [Num, readonly [number, number, boolean]][]) {
    const n = number(f[k]), bad = f[k] ? !(n >= least && n <= most) || (whole && !Number.isInteger(n)) : k === "calls" || k === "seconds"
    if (bad) out[k] = `${whole ? "A whole number" : "A number"} from ${least} to ${most}`
  }
  return out
}
/** What is sent. The key only when one was typed: the server goes on with the one it keeps for this address. */
export function specOf(f: Fields): Record<string, unknown> {
  const nums = Object.fromEntries((Object.keys(NUMBERS) as Num[]).map((k) => [k, f[k] ? number(f[k]) : null]))
  return { url: f.url.trim(), model: f.model, thinking: f.thinking ? f.thinking === "true" : null, ...nums, ...(f.key ? { key: f.key } : {}) }
}
