// The model in use and the change to another one (/v1/model-choice, serve/model_choice.py): what the server sent, as the page shows it.
import { isNum } from "@/lib/format"

export interface Choice { name: string; file: string; bytes: number | null; lacks: string[] }
export interface ModelChoice {
  model: string
  /** The model was just changed to and has not loaded yet: when it does not, the server goes back by itself. */
  trial: boolean
  failed: { model: string; why: string } | null
  switching: { model: string; stopping: boolean; requests: number } | null
  models: Choice[]
}

const text = (v: unknown): string => (typeof v === "string" ? v : "")
const object = (v: unknown): Record<string, unknown> | null => (v && typeof v === "object" ? (v as Record<string, unknown>) : null)

/** Null when the server has no choice of models. */
export function readChoice(raw: unknown): ModelChoice | null {
  const r = object(raw), failed = object(r?.failed), to = object(r?.switching)
  if (!r?.available || !Array.isArray(r.models)) return null
  return {
    model: text(r.model), trial: r.trial === true,
    failed: failed ? { model: text(failed.model), why: text(failed.why) } : null,
    switching: to ? { model: text(to.model), stopping: to.phase === "stopping", requests: isNum(to.requests) ? to.requests : 0 } : null,
    models: r.models.flatMap((v) => { const m = object(v); return m ? [{ name: text(m.name), file: text(m.file), bytes: isNum(m.bytes) ? m.bytes : null, lacks: Array.isArray(m.lacks) ? m.lacks.map(text) : [] }] : [] }),
  }
}

/** What is said before a change. */
export const asks = (from: string): string =>
  `Running answers of ${from} end first, new requests are refused meanwhile. Then the engine stops and the other model loads, which takes a minute or more. When it does not load, ${from} comes back by itself.`

/** What goes on, in one line; empty when nothing does. */
export function progress(c: ModelChoice): string {
  const to = c.switching
  if (!to) return c.trial ? `${c.model} is starting for the first time. When it does not load, the model before comes back by itself.` : ""
  if (to.stopping) return `Stopping ${c.model}, then ${to.model} starts. The page connects again by itself.`
  return to.requests ? `Waiting for ${to.requests} running ${to.requests === 1 ? "request" : "requests"}, then ${to.model} starts.` : `Changing to ${to.model}.`
}
