// A reply in the order it was written. The engine sends its thinking, its tools and its text as three streams, and a model may write a sentence, think on and use tools again: where each
// such stretch begins is noted while they come (`Stretch`, kept in the reply's `meta.order`). What goes back to the engine does not know of it.
import type { PrivateStep } from "@/api/types"

/** So much of the text, the thinking and the tools was there when it began. `from`, `to`: its thinking and tools, in seconds since the reply was asked for, as the steps have them. */
export interface Stretch { text: number; reasoning: number; steps: number; from: number; to?: number }

/** Notes the stretches of a reply that comes. `now`: seconds since it was asked for. */
export function noted(now: () => number) {
  const list: Stretch[] = []
  return {
    /** More thinking, or a new tool, is about to come behind what is there: a new stretch, if there was text since the last one began. */
    work(content: string, reasoning: string, steps: number) {
      if (!list.length || content.slice(list.at(-1)!.text).trim()) list.push({ text: content.length, reasoning: reasoning.length, steps, from: now() })
    },
    /** Text or a call for the page came: the thinking is over. */
    said() { const s = list.at(-1); if (s && s.to === undefined) list[list.length - 1] = { ...s, to: now() } },
    /** Only a reply with more than one needs them. */
    all: (): Stretch[] | undefined => (list.length > 1 ? [...list] : undefined),
  }
}

const FENCE = /^\s*(?:[-*+>]\s+|\d+[.)]\s+)*(`{3,}|~{3,})/
function inFence(text: string): boolean {
  let open = ""
  for (const line of text.split("\n")) {
    const mark = FENCE.exec(line)?.[1]
    if (mark) open = !open ? mark : mark[0] === open[0] && mark.length >= open.length ? "" : open
  }
  return !!open
}
/** Nothing that stands for itself goes through this place: no block of code, and no line. */
const whole = (content: string, at: number): boolean => (at >= content.length || content[at] === "\n" || content[at - 1] === "\n") && !inFence(content.slice(0, at))

export interface Part { reasoning: string; steps: PrivateStep[]; content: string; from?: number; to?: number }

/** The parts whose thinking the loop guard closed. Thinking comes before the text of its part, so it is the last part that begins at or before the mark. */
export function closedIn(parts: Part[], guard: { did: string; text: number }[] | undefined): Set<number> {
  const starts: number[] = []
  parts.reduce((at, p) => { starts.push(at); return at + p.content.length }, 0)
  return new Set(guard?.filter((g) => g.did === "thinking").map((g) => starts.findLastIndex((at) => at <= g.text)))
}

/** The parts of a reply, each its thinking and tools and then its text. Without `order`, or where a cut would go through a block, they stay together. */
export function partsOf(content: string, reasoning: string, steps: PrivateStep[], order: Stretch[] | undefined): Part[] {
  const starts = (order ?? []).filter((s, i) => !i || whole(content, s.text))
  if (starts.length < 2) return [{ reasoning, steps, content }]
  const end = (i: number) => starts[i + 1] ?? { text: content.length, reasoning: reasoning.length, steps: steps.length }
  return starts.map((s, i) => {
    const next = starts[i + 1] as Stretch | undefined, [from, to] = [i ? s.reasoning : 0, end(i).reasoning], first = i ? s.steps : 0, own = steps.slice(first, end(i).steps)
    let thought = reasoning.slice(from, to)
    // a tool that was still at work while text came, such as a job, has its record in the thinking of a later part: it goes with the tool
    const strays = steps.filter((x, n) => (n < first || n >= end(i).steps) && x.from !== null && x.to !== null && x.from >= from && x.from < to).sort((a, b) => b.from! - a.from!)
    for (const x of strays) thought = thought.slice(0, x.from! - from) + thought.slice(x.to! - from)
    const moved = own.map((x): PrivateStep => {
      if (x.from === null || x.to === null) return x
      if (x.from >= to) { const at = thought.length; thought += reasoning.slice(x.from, x.to); return { ...x, from: at, to: thought.length } }
      const back = from + strays.reduce((n, y) => n + (y.from! < x.from! ? y.to! - y.from! : 0), 0)
      return { ...x, from: x.from - back, to: x.to - back }
    })
    return { reasoning: thought, steps: moved, content: content.slice(i ? s.text : 0, end(i).text), from: s.from, to: order!.findLast((o) => !next || o.text < next.text)?.to }
  })
}
