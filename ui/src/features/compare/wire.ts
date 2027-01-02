// What the server says about comparisons (serve/comparisons.py), and how the page's `Run` is made of it and goes on with each event. No React.
import { isOver } from "./domain"
import type { Figures, Kept, Measured, Mended, Run, Side, Speeds, State, Try } from "./domain"
import type { Kind } from "./kinds"

/** What comparisons do while another request runs: `share` gives their places in the engine to those that need them, `pause` stands still. */
export type WhenBusy = "share" | "pause"
/** One for all comparisons. `limit` is for all their answers together, with "share", while something else runs: percent of the engine's time, or tokens a second. `why_not`: a sentence, when the engine cannot keep to one. */
export interface Setting { when_busy: WhenBusy; limit: { unit: "percent" | "tokens"; value: number } | null; can_limit: boolean; why_not: string | null }
/** All at once, one after another, or alias by alias, each answer alone at the engine so that its speed can be measured. */
export type Order = "all" | "one" | "measured"
export interface Asked { prompt: string; kind: Kind; instruction: string; title: string; aliases: { model: string; effort?: string | null }[]; repeats: number; order: Order; retries: number; temperature: number | null; files: Kept[] }
/** What was sent to start one: what is left out is as usual. */
export type Start = globalThis.Pick<Asked, "prompt" | "kind" | "aliases"> & Partial<Omit<Asked, "files">> & { files?: object[] }

export type RunState = "queued" | "running" | "paused" | "done" | "stopped"
/** Of `paused`: hand, request. Of `queued`: queue (others go first), hand (the queue is paused), model (its model is not in use). Of both and of `running`: engine (it takes no requests now). `busy`: one that measures waits until nothing else runs. `limit`: all that is under way rests, to keep to the limit. */
export type Why = "hand" | "request" | "busy" | "limit" | "queue" | "model" | "engine" | null
/** `agent`: the web agent, in this chat. */
export interface By { who: "hand" | "agent"; chat: string | null }
/** An alias as it was when it was asked. */
export interface Was { display?: string | null; avatar?: string | null; defaults?: Record<string, unknown>; adapters?: { id: string; strength: number }[] }
interface Head { id: string; title: string; kind: Kind; state: RunState; why: Why; place: number | null; by: By; at: number; started: number | null; ended: number | null; base?: string | null; /** With `why` "model": the one that is not in use. */ waits_for?: string | null }
/** One in the history. */
export interface Row extends Head { prompt: string; repeats: number; /** Set by hand for all; null: each alias kept its own. */ temperature: number | null; columns: { model: string; effort: string | null; display?: string | null; avatar?: string | null; speed?: Speeds | null }[]; order?: Order; counts: Record<Answer["state"] | "all", number>; /** Of those that are over; null for text. `retries`: all that were used. */ checked: { at_once: number; mended: number; faulty: number; partly: number; no_browser: number; retries: number } | null; /** How many. */ files: number; /** Why the first one failed. */ error: string | null }
/** One runs, the others wait in this order. */
export interface Queue { setting?: Setting; paused: boolean; running: Row | null; waiting: Row[] }
/** Its answers that are over. */
export const ended = (r: Row): number => r.counts.done + r.counts.failed + r.counts.stopped
/** What was found wrong, as facts. Its words come from the model's page. */
export interface Fault { kind: "none" | "cut" | "form" | "script" | "outside" | "empty" | "endless"; text: string; line: number | null; source: string | null; /** From where it was called, the innermost first. */ stack?: [string, number][] }
/** `browser`: it was run in one; else only its text was looked at. */
export interface Check { /** Null: nothing was found, but not all of it could be tried. */ sound: boolean | null; browser: boolean; /** What it uses that the checker cannot try, "WebGL"; no fault of the answer. */ gaps: string[]; errors: Fault[]; /** Seen, but no faults: "asks for a font from the internet; ..." */ notes: string[] }
interface Counts { prompt_tokens: number | null; /** thinking and answer together. */ tokens: number | null; thinking_tokens: number | null; answer_tokens: number | null }
/** How a retry was made; an older server says nothing of it. */
interface How { by?: Mended["by"]; patch?: string; places?: number | null; left_out?: number | null; /** What a reader said was wrong, when it was asked for by hand. */ said?: string | null }
export interface Tried extends How { try: number; thinking: string; text: string; finish: string | null; figures: Counts; check: Check | null }
/** An event brings no texts, neither its own nor those of the earlier tries. */
type Head_ = Omit<Answer, "text" | "thinking" | "patch" | "earlier"> & { earlier: Omit<Tried, "text" | "thinking" | "patch">[] }
export interface Answer extends How {
  /** How many retries it may have, once one was asked for by hand; null: as all of them. */ retries?: number | null
  /** 1: the first one, 2: the first retry. */ try: number; check: Check | null; earlier: Tried[]; /** Of all tries together, once it is over. */ total: Omit<Counts, "prompt_tokens"> | null
  n: number; column: number; repeat: number; state: "waiting" | "reading" | "writing" | "checking" | "paused" | "done" | "stopped" | "failed"; why: Why | "faulty"
  thinking: string; text: string; finish: string | null; error: string | null; /** It was cut and asked again from its start. */ anew: { why: "restart" | "dropped" | "skipped"; at: number; times: number } | null; /** What of its alias was not any more as in `was`. */ changed?: string[]
  started: number | null; ended: number | null; figures: Counts; /** Of its first try, and only with `order` "measured". */ speed?: { rate: number | null; why: string | null; interrupted: number; first_s: number | null; read: number | null; reused: number | null } | null
}
export interface Whole extends Head { seq: number; /** Five for each repeat; null: not found yet, or asked before there were any. */ keywords?: string[][] | null; pack?: string | null; measured_on?: Measured | null; asked: Asked; columns: { model: string; effort: string | null; was: Was; speed?: Speeds | null; /** Of an alias that was added while another model or pack was in use. */ base?: string; pack?: string }[]; /** In the order they are asked, which `order` decides: go by `column` and `repeat`. */ answers: Answer[] }

const STATE: Record<Answer["state"], State> = { waiting: "waits", reading: "reads", writing: "writes", checking: "checks", paused: "paused", done: "done", stopped: "stopped", failed: "failed" }
const known = (v: number | null | undefined) => v ?? undefined

const figuresOf = (f: Counts): Figures => ({ tokens: known(f.tokens), thought: known(f.thinking_tokens), answer: known(f.answer_tokens), prompt: known(f.prompt_tokens) })
/** What an answer consists of; it comes in pieces. */
type Words = globalThis.Pick<Side, "text" | "thinking" | "patch">
const NOTHING: Words = { text: "", thinking: "", patch: "" }
const triedOf = (t: Omit<Tried, "text" | "thinking" | "patch">, had: Words = NOTHING): Try => ({ text: had.text, thinking: had.thinking, patch: had.patch, by: t.by ?? null, places: t.places ?? null, leftOut: t.left_out ?? null, said: t.said ?? null, figures: figuresOf(t.figures), check: t.check })
/** An answer as the page has it, with its texts. */
export function sideOf(a: Head_, { text, thinking, patch }: Words, earlier: Try[], go: number): Side {
  const said = !!text.trim(), own = figuresOf(a.figures), first = earlier[0]?.figures ?? own, faulty = a.state === "failed" && a.why === "faulty"
  let state = STATE[a.state], why = a.error ?? undefined
  if (state === "writes" && !said && !patch) state = "thinks"
  if (state === "done" && !said) { state = "failed"; why ??= a.finish === "length" ? "It reached its token limit before it answered." : "It ended without an answer." }
  else if (state === "done" && a.finish === "length") why = "Cut off at its token limit: its count is no fair one."
  const tokens = known(a.total?.tokens) ?? (earlier.length ? undefined : own.tokens)
  return {
    n: a.n, state, text, thinking, patch, by: a.by ?? null, places: a.places ?? null, leftOut: a.left_out ?? null, said: a.said ?? null, retries: a.retries ?? undefined, why, go, own, earlier, faulty: faulty || undefined, check: a.check ?? null, cut: a.finish === "length" || undefined, held: a.why === "busy" || a.why === "limit" ? a.why : a.state === "paused" ? (a.why === "hand" ? "hand" : "request") : undefined, speed: a.speed ? { rate: a.speed.rate, why: a.speed.why, interrupted: a.speed.interrupted, first: a.speed.first_s, read: a.speed.read, reused: a.speed.reused } : null, anew: a.anew?.why, changed: a.changed?.length ? a.changed : undefined,
    figures: { tokens, thought: first.thought, answer: first.answer, prompt: first.prompt, more: earlier.length && tokens !== undefined && first.tokens !== undefined ? tokens - first.tokens : undefined },
  }
}

type Told = Omit<Run, "order" | "hidden">
const head = (w: Omit<Whole, "answers">): Omit<Told, "sides" | "columns"> => ({
  id: w.id, title: w.title, state: w.state, why: w.why, place: w.place ?? null, by: w.by ?? { who: "hand", chat: null }, at: w.at, kind: w.kind, prompt: w.asked.prompt, note: w.asked.instruction ?? "", files: w.asked.files ?? [], times: w.asked.repeats, way: w.asked.order, speeds: w.columns.map((c) => c.speed ?? null), measured: w.measured_on ?? null,
  temperature: w.asked.temperature ?? null, keywords: w.keywords ?? null, retries: w.asked.retries ?? 0, model: w.base ?? undefined, pack: w.pack ?? undefined, waitsFor: w.waits_for ?? undefined,
})
/** A whole one, in the place of what the page had. A page or drawing that did not merely grow since then is drawn from its beginning. */
export function toldOf(w: Whole, had?: Told | null): Told {
  const same = had?.id === w.id ? had : null
  return {
    ...head(w), columns: same && same.columns.length === w.columns.length ? same.columns : w.columns.map((c) => ({ model: c.model, effort: c.effort ?? "", avatar: c.was?.avatar ?? undefined, was: c.was, base: c.base, pack: c.pack })),
    // round after round, whatever the order they are asked in
    sides: [...w.answers].sort((a, b) => a.repeat - b.repeat || a.column - b.column).map((a) => {
      const was = same?.sides.find((s) => s.n === a.n), earlier = a.earlier.map((t) => triedOf(t, { ...t, patch: t.patch ?? "" })), first = a.earlier[0]?.text ?? a.text
      return sideOf(a, { ...a, patch: a.patch ?? "" }, earlier, !was ? 0 : first.startsWith(was.earlier[0]?.text ?? was.text) ? was.go : was.go + 1)
    }),
  }
}

export type Event =
  | { event: "snapshot"; data: { comparison: Whole } } | { event: "comparison"; data: { comparison: Omit<Whole, "answers"> } }
  | { event: "answer"; data: { answer: Head_; cleared?: boolean } } | { event: "text"; data: { n: number; thinking: string; text: string; patch?: string } }
/** The next state; answers without news stay the same objects, so that only a column with news is drawn anew. */
export function after(run: Told | null, e: Event): Told | null {
  if (e.event === "snapshot") return toldOf(e.data.comparison, run)
  if (!run) return run
  if (e.event === "comparison") return { ...run, ...head(e.data.comparison) }
  const put = (n: number, f: (s: Side) => Side) => ({ ...run, sides: run.sides.map((s) => (s.n === n ? f(s) : s)) })
  if (e.event === "answer") {
    const { answer: a, cleared } = e.data
    return put(a.n, (s) => {
      // the text that is there becomes the last of the earlier tries when a retry begins; asked anew it is void
      const retry = a.earlier.length > s.earlier.length, had = retry ? [...s.earlier, s] : s.earlier, earlier = a.earlier.map((t, k) => triedOf(t, had[k]))
      // the same retry goes on with the whole file: what its changes led to is no answer any more, but stays drawn; not when it ends before it has one
      const instead = !retry && a.by === "file" && !!s.text && !!earlier.length && !a.anew, drawn = cleared ? (instead ? s.text : undefined) : isOver(STATE[a.state]) && !s.text.trim() ? undefined : s.drawn
      // what was drawn is drawn from its beginning; where nothing was, as after changes that were none, the try before stays as it stands
      return { ...(cleared ? sideOf(a, NOTHING, earlier, s.go + (retry || instead || !s.text ? 0 : 1)) : sideOf(a, s, earlier, s.go)), drawn }
    })
  }
  if (e.event === "text") {
    const { n, text, thinking, patch = "" } = e.data
    return put(n, (s) => { const all = s.text + text, changes = s.patch + patch; return { ...s, text: all, thinking: s.thinking + thinking, patch: changes, state: isAtWork(s.state) ? (all.trim() || changes ? "writes" : "thinks") : s.state } })
  }
  return run
}
const isAtWork = (s: State) => s === "waits" || s === "reads" || s === "thinks" || s === "writes"
