import { expect, test } from "bun:test"

import type { Run, Side } from "../domain"
import { saidOf } from "../poster/said"

const side = (tokens: number | undefined, more: Partial<Side> = {}): Side => ({ n: 0, state: "done", text: "x", thinking: "", figures: tokens === undefined ? {} : { tokens, thought: 10, answer: tokens - 10 }, own: {}, check: null, earlier: [], speed: null, go: 0, by: null, patch: "", places: null, leftOut: null, ...more }) as Side
const was = (defaults: Record<string, unknown>, adapters: { id: string; strength: number }[] = []) => ({ defaults, adapters })
const run = (sides: Side[], columns: object[], more: Partial<Run> = {}): Run => ({ kind: "html", times: 1, way: "all", speeds: [], measured: null, temperature: null, hidden: false, order: columns.map((_, i) => i), columns: columns.map((c) => ({ model: "a", effort: "", ...c })), sides, ...more }) as Run
const say = (r: Run) => saidOf(r, r.order.map(() => ({ hidden: r.hidden })), r.order.map((at) => Array.from({ length: r.times }, (_, k) => k * r.order.length + at)))

test("only what differs stands at a card, the rest is said once; what nobody chose is not said", () => {
  const two = say(run([side(100), side(90)], [{ was: was({ reasoning_effort: "high", temperature: 0.6 }) }, { was: was({ reasoning_effort: "high", temperature: 0.2 }, [{ id: "coder-lora", strength: 0.8 }]) }]))
  expect([two.same, two.cards.map((c) => c.note)]).toEqual([["high thinking"], ["Temperature 0.6", "With coder-lora at 0.8, temperature 0.2"]])
  // a temperature by hand is the same for all; the level of a pick goes before that of its alias
  const set = say(run([side(100), side(90)], [{ effort: "none", was: was({ temperature: 0.6 }) }, { was: was({ reasoning_effort: "low", temperature: 0.2 }) }], { temperature: 0 }))
  expect([set.same, set.cards.map((c) => c.note)]).toEqual([["temperature 0"], ["No thinking", "Low thinking"]])
})
test("the fewest tokens are marked only where it is a fact, and never for an answer that was cut or is faulty", () => {
  const best = (...sides: Side[]) => say(run(sides, sides.map(() => ({})))).cards.map((c) => c.figures.map((f) => f.best).join()).join(" ")
  expect([best(side(100), side(90)), best(side(90), side(90)), best(side(100), side(undefined)), best(side(100), side(90, { cut: true })), best(side(100), side(90, { faulty: true }))]).toEqual(["false true", "false false", "false false", "false false", "false false"])
  const fast = say(run([side(100), side(90)], [{}, {}], { way: "measured", speeds: [{ median: 41.3, low: 41.3, high: 41.3, of: 1 }, { median: 38, low: 38, high: 38, of: 1 }] })).cards
  expect(fast.map((c) => c.figures.map((f) => [f.big, f.labels.at(-1), f.best]))).toEqual([[["41.3", "t/s, highest", true], ["100", "tokens", false]], [["38.0", "t/s", false], ["90", "fewest tokens", true]]])
})
test("with hidden names nothing tells who it is", () => {
  const r = say(run([side(100), side(90)], [{ was: was({ temperature: 0.6 }) }, { was: was({ temperature: 0.2 }) }], { hidden: true, way: "measured", speeds: [null, null] }))
  expect(r).toEqual({ same: [], measured: "", cards: [0, 1].map(() => ({ note: "", figures: [], outs: [{ tokens: null, verdict: null, line: [] }] })) })
})
