// The model in use and the change to another one (/v1/model-choice, serve/model_choice.py): what the server sent, as the page shows it.
import { bytes, duration, isNum } from "@/lib/format"

export interface Choice {
  name: string
  /** What requests call it, when that is not its name: two packs of one model have one alias. */
  alias: string
  /** A few words on it, from the config file. */
  about: string
  file: string
  bytes: number | null
  lacks: string[]
  /** Another pack of the model in use: requests wait through the change, and the server and the page go on. */
  waits: boolean
  /** How many seconds requests waited at the last such change to it. */
  took: number | null
  /** Where its file comes from, of one that is not on the disk: the whole size, what is still to come and the room there is for it. */
  source: { repo: string; bytes: number; missing: number; free: number } | null
}
/** The file that is fetched, or what one that was given up left behind. */
export interface Fetching { model: string; phase: string; have: number; bytes: number; perS: number | null; why: string }
export interface ModelChoice {
  model: string
  /** The model was just changed to and has not loaded yet: when it does not, the server goes back by itself. */
  trial: boolean
  failed: { model: string; why: string } | null
  switching: { model: string; phase: string; requests: number } | null
  fetch: Fetching | null
  models: Choice[]
}

const text = (v: unknown): string => (typeof v === "string" ? v : "")
const count = (v: unknown): number => (isNum(v) ? v : 0)
const object = (v: unknown): Record<string, unknown> | null => (v && typeof v === "object" ? (v as Record<string, unknown>) : null)

/** Null when the server has no choice of models. */
export function readChoice(raw: unknown): ModelChoice | null {
  const r = object(raw), failed = object(r?.failed), to = object(r?.switching), f = object(r?.fetch)
  if (!r?.available || !Array.isArray(r.models)) return null
  return {
    model: text(r.model), trial: r.trial === true,
    failed: failed ? { model: text(failed.model), why: text(failed.why) } : null,
    switching: to ? { model: text(to.model), phase: text(to.phase), requests: count(to.requests) } : null,
    fetch: f ? { model: text(f.model), phase: text(f.phase), have: count(f.have), bytes: count(f.bytes), perS: isNum(f.per_s) ? f.per_s : null, why: text(f.why) } : null,
    models: r.models.flatMap((v) => {
      const m = object(v), from = object(m?.source)
      return m ? [{
        name: text(m.name), alias: text(m.alias), about: text(m.about), waits: m.waits === true, took: isNum(m.took) ? m.took : null, file: text(m.file), bytes: isNum(m.bytes) ? m.bytes : null, lacks: Array.isArray(m.lacks) ? m.lacks.map(text) : [],
        source: from ? { repo: text(from.repo), bytes: count(from.bytes), missing: count(from.missing), free: count(from.free) } : null,
      }] : []
    }),
  }
}

/** What is said before a change. */
export const asks = (from: string, to?: Choice | null): string => to?.waits
  ? `Running answers end first. New requests wait and are answered by ${to.name}: nothing is answered while the engine stops and loads the other file from the disk${to.took ? ` (${duration(to.took)} the last time)` : ""}. Conversations are read anew the first time. When ${to.name} does not load, ${from} comes back by itself.`
  : `Running answers of ${from} end first, new requests are refused meanwhile. Then the engine stops and the other model loads, which takes a minute or more. When it does not load, ${from} comes back by itself.`

/** What is said before a model is fetched. */
export const asksFetch = (from: string, s: NonNullable<Choice["source"]>): string =>
  `${bytes(s.missing)} are fetched from Hugging Face (${s.repo}); ${bytes(s.free)} of the disk can be used. ${from} goes on serving meanwhile, and you can cancel. When the file is whole, the change begins by itself: running answers end first, then the engine stops and the other model loads. When it does not load, ${from} comes back by itself.`

/** How far the fetch is, in one line. */
export function fetching(f: Fetching): string {
  if (f.phase === "stopping") return `Ending the download of ${f.model}.`
  if (f.phase === "reading") return `Checking what is already there of ${f.model}: ${bytes(f.have)}.`
  const far = `${bytes(f.have)} of ${bytes(f.bytes)}`
  if (f.phase === "waiting") return `Fetching ${f.model}, ${far}. Trying again: ${f.why}.`
  return `Fetching ${f.model}, ${far}${f.perS ? `, ${bytes(f.perS)}/s, ${duration((f.bytes - f.have) / f.perS)} left` : ""}. The change follows by itself.`
}

/** What goes on, in one line; empty when nothing does. */
export function progress(c: ModelChoice): string {
  const to = c.switching
  if (!to) return c.trial ? `${c.model} is starting for the first time. When it does not load, the model before comes back by itself.` : ""
  if (to.phase === "checking") return `Checking ${to.model}. ${c.model} still answers.`
  if (to.phase === "changing") return `${to.model} is loading. New requests wait for it.`
  if (to.phase === "stopping") return `Stopping ${c.model}, then ${to.model} starts. The page connects again by itself.`
  return to.requests ? `Waiting for ${to.requests} running ${to.requests === 1 ? "request" : "requests"}, then ${to.model} starts.` : `Changing to ${to.model}.`
}
