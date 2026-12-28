// A growing Markdown text. What stands before the last safe place is drawn once and never read again, so a long answer costs no more than a short one.
import { createView, parse, type Fence } from "@/lib/md"

const FENCE = /^ {0,3}(`{3,}|~{3,})/
/** The first line of something new: after an empty line, not indented, and not (or not yet) an item that could go on with the list above. */
const FRESH = /^(?:[^\s\d*+-]|\*\*)/

/** The last place after `from` where a new block begins, or `from`. */
export function lastBreak(text: string, from: number): number {
  let at = from, found = from, empty = false, fence = ""
  while (at < text.length) {
    const end = text.indexOf("\n", at), line = text.slice(at, end < 0 ? text.length : end)
    if (!fence && empty && FRESH.test(line)) found = at
    const mark = FENCE.exec(line)?.[1]
    if (mark) fence = !fence ? mark : mark[0] === fence[0] && mark.length >= fence.length ? "" : fence
    empty = !line.trim()
    if (end < 0) break
    at = end + 1
  }
  return found
}

/** So much text may be read again at every update: looking for a place to cut costs more than it saves below this. */
const TAIL = 1500
const keys = (text: string) => parse(text).map((b) => JSON.stringify(b)).join("\n")

/** Same result as drawing the whole text anew: a part is only left behind when the parser reads both sides alike with and without the cut. */
export function createStream(box: HTMLElement, fence?: Fence): { update(text: string, done?: boolean): void } {
  let view = createView(box, undefined, fence), kept = "", tried = 0
  return {
    update(text, done = false) {
      if (!text.startsWith(kept)) { box.replaceChildren(); view = createView(box, undefined, fence); kept = ""; tried = 0 }
      const from = kept.length, cut = text.length - from > TAIL ? lastBreak(text, from) : from
      if (cut > from && cut !== tried) {
        tried = cut
        const before = text.slice(from, cut), after = text.slice(cut)
        if (`${keys(before)}\n${keys(after)}` === keys(before + after)) {
          view.update(before, true)
          view = createView(box, undefined, fence)
          kept = text.slice(0, cut)
        }
      }
      view.update(text.slice(kept.length), done)
    },
  }
}
