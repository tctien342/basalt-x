// What the server says about comparisons (serve/comparisons.py), and how the page's `Run` is made of it and goes on with each event. No React.
import type { Kept, Run, Side, State } from "./domain"
import type { Kind } from "./kinds"

/** What the comparison does when a request comes: `share` gives its places in the engine to those that need them, `pause` stands still. */
export type WhenBusy = "share" | "pause"
export interface Asked { prompt: string; kind: Kind; instruction: string; title: string; aliases: { model: string; effort?: string | null }[]; repeats: number; order: "all" | "one"; when_busy: WhenBusy; temperature: number | null; seed: number | null; files: Kept[] }
/** What was sent to start one: what is left out is as usual. */
export type Start = globalThis.Pick<Asked, "prompt" | "kind" | "aliases"> & Partial<Omit<Asked, "files">> & { files?: object[] }

export type RunState = "queued" | "running" | "paused" | "done" | "stopped"
/** Of `paused`: hand, request. Of `queued`: queue (others go first), hand (the queue is paused), model (its model is not in use). Of both and of `running`: engine (it takes no requests now). */
export type Why = "hand" | "request" | "queue" | "model" | "engine" | null
/** `agent`: the web agent, in this chat. */
export interface By { who: "hand" | "agent"; chat: string | null }
interface Was { display?: string | null; avatar?: string | null }
interface Head { id: string; title: string; kind: Kind; state: RunState; why: Why; place: number | null; by: By; at: number; started: number | null; ended: number | null; base?: string | null }
/** One in the history. */
export interface Row extends Head { prompt: string; repeats: number; when_busy: WhenBusy; columns: { model: string; effort: string | null; display?: string | null; avatar?: string | null }[]; counts: Record<Answer["state"] | "all", number>; /** How many. */ files: number; /** Why the first one failed. */ error: string | null }
/** One runs, the others wait in this order. */
export interface Queue { paused: boolean; running: Row | null; waiting: Row[] }
/** Its answers that are over. */
export const ended = (r: Row): number => r.counts.done + r.counts.failed + r.counts.stopped
export interface Answer {
  n: number; column: number; repeat: number; seed: number | null; state: "waiting" | "reading" | "writing" | "paused" | "done" | "stopped" | "failed"; why: Why
  thinking: string; text: string; finish: string | null; error: string | null; /** It was cut and asked again from its start. */ anew: { why: "restart" | "dropped" | "skipped"; at: number; times: number } | null; /** What of its alias was not any more as in `was`. */ changed?: string[]
  started: number | null; ended: number | null; figures: { prompt_tokens: number | null; /** thinking and answer together. */ tokens: number | null; thinking_tokens: number | null; answer_tokens: number | null }}
export interface Whole extends Head { seq: number; when_busy: WhenBusy; asked: Asked; columns: { model: string; effort: string | null; was: Was }[]; answers: Answer[] }

const STATE: Record<Answer["state"], State> = { waiting: "waits", reading: "reads", writing: "writes", paused: "paused", done: "done", stopped: "stopped", failed: "failed" }
const known = (v: number | null | undefined) => v ?? undefined

/** An answer as the page has it. `text` and `thinking` are the whole ones: an event that has none goes on with those that are there. */
export function sideOf(a: Omit<Answer, "text" | "thinking">, text: string, thinking: string, go: number): Side {
  const f = a.figures, said = !!text.trim()
  let state = STATE[a.state], why = a.error ?? undefined
  if (state === "writes" && !said) state = "thinks"
  if (state === "done" && !said) { state = "failed"; why ??= a.finish === "length" ? "It reached its token limit before it answered." : "It ended without an answer." }
  else if (state === "done" && a.finish === "length") why = "Cut off at its token limit: its count is no fair one."
  return {
    n: a.n, state, text, thinking, why, go, held: a.state === "paused" ? (a.why === "hand" ? "hand" : "request") : undefined, anew: a.anew?.why, changed: a.changed?.length ? a.changed : undefined, cut: a.finish === "length" || undefined,
    figures: { tokens: known(f.tokens), thought: known(f.thinking_tokens), answer: known(f.answer_tokens), prompt: known(f.prompt_tokens) },
  }
}

type Told = Omit<Run, "order" | "hidden">
const head = (w: Omit<Whole, "answers">): Omit<Told, "sides" | "columns"> => ({
  id: w.id, title: w.title, state: w.state, why: w.why, place: w.place ?? null, by: w.by ?? { who: "hand", chat: null }, at: w.at, kind: w.kind, prompt: w.asked.prompt, note: w.asked.instruction ?? "", files: w.asked.files ?? [], times: w.asked.repeats, oneByOne: w.asked.order === "one",
  temperature: w.asked.temperature ?? null, seed: w.asked.seed ?? null, whenBusy: w.when_busy, model: w.base ?? undefined,
})
/** A whole one, in the place of what the page had. A page or drawing that did not merely grow since then is drawn from its beginning. */
export function toldOf(w: Whole, had?: Told | null): Told {
  const same = had?.id === w.id ? had : null
  return {
    ...head(w), columns: same?.columns ?? w.columns.map((c) => ({ model: c.model, effort: c.effort ?? "", avatar: c.was?.avatar ?? undefined })),
    sides: w.answers.map((a, i) => { const was = same?.sides[i]; return sideOf(a, a.text, a.thinking, !was ? 0 : a.text.startsWith(was.text) ? was.go : was.go + 1) }),
  }
}

export type Event =
  | { event: "snapshot"; data: { comparison: Whole } } | { event: "comparison"; data: { comparison: Omit<Whole, "answers"> } }
  | { event: "answer"; data: { answer: Omit<Answer, "text" | "thinking">; cleared?: boolean } } | { event: "text"; data: { n: number; thinking: string; text: string } }
/** The next state; answers without news stay the same objects, so that only a column with news is drawn anew. */
export function after(run: Told | null, e: Event): Told | null {
  if (e.event === "snapshot") return toldOf(e.data.comparison, run)
  if (!run) return run
  if (e.event === "comparison") return { ...run, ...head(e.data.comparison) }
  const put = (n: number, f: (s: Side) => Side) => ({ ...run, sides: run.sides.map((s) => (s.n === n ? f(s) : s)) })
  if (e.event === "answer") { const { answer, cleared } = e.data; return put(answer.n, (s) => (cleared ? sideOf(answer, "", "", s.go + 1) : sideOf(answer, s.text, s.thinking, s.go))) }
  if (e.event === "text") {
    const { n, text, thinking } = e.data
    return put(n, (s) => { const all = s.text + text; return { ...s, text: all, thinking: s.thinking + thinking, state: isAtWork(s.state) ? (all.trim() ? "writes" : "thinks") : s.state } })
  }
  return run
}
const isAtWork = (s: State) => s === "waits" || s === "reads" || s === "thinks" || s === "writes"
