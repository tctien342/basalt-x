/** A rendered prompt cut into what the page shows: turns, their pieces, and the way between a piece and its line in the template. */
import type { PartKind, Segment } from "./domain"

export interface Piece { /** Of the server's list. */ n: number; kind: PartKind; line: number | null; text: string }
/** The pieces of one message, or of what stands between messages. `kind` names the whole. */
export interface Turn { message: number | null; kind: PartKind; pieces: Piece[] }

/** The text of each segment; what none of them covers comes as "other", so nothing of the prompt is ever left out. */
export function cut(prompt: string, segments: readonly Segment[]): Piece[] {
  // the server counts code points, a text of the page's counts UTF-16
  const plain = !/[\ud800-\udfff]/.test(prompt), points = plain ? null : [...prompt], size = points?.length ?? prompt.length
  const part = (from: number, to: number) => (points ? points.slice(from, to).join("") : prompt.slice(from, to)), out: Piece[] = []
  let at = 0
  segments.forEach((s, n) => {
    const from = Math.max(at, s.from), to = Math.min(size, s.to)
    if (from > at) out.push({ n: -1, kind: "other", line: null, text: part(at, from) })
    if (to > from) out.push({ n, kind: s.kind, line: s.line, text: part(from, to) })
    at = Math.max(at, to)
  })
  if (at < size) out.push({ n: -1, kind: "other", line: null, text: part(at, size) })
  return out
}

/** Which kind a whole turn is called by: what is asked for, before what is thought or called in it. */
const NAMES: readonly PartKind[] = ["generation", "tool_result", "system", "tools", "user", "assistant", "thinking", "tool_call", "other", "marker"]
export function turns(prompt: string, segments: readonly Segment[]): Turn[] {
  const out: Turn[] = []
  for (const p of cut(prompt, segments)) {
    const s = segments[p.n], message = s ? s.message : out.at(-1)?.message ?? null, last = out.at(-1), begins = s?.kind === "generation" && !last?.pieces.some((x) => x.kind === "generation")
    if (last && last.message === message && !begins) last.pieces.push(p)
    else out.push({ message, kind: "other", pieces: [p] })
  }
  for (const t of out) t.kind = NAMES.find((k) => t.pieces.some((p) => p.kind === k)) ?? "other"
  return out
}
/** A text with its spaces and line ends made visible. */
export const visible = (text: string): string => text.replaceAll(" ", "·").replaceAll("\t", "→").replaceAll("\n", "↵\n")
