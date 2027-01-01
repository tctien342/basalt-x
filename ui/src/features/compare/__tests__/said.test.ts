import { expect, test } from "bun:test"

import type { Run, Side } from "../domain"
import { saidOf, type Picked } from "../poster/said"

const side = (tokens: number | undefined, more: Partial<Side> = {}): Side => ({ n: 0, state: "done", text: "x", thinking: "", figures: tokens === undefined ? {} : { tokens, thought: 10, answer: tokens - 10 }, own: {}, check: null, earlier: [], speed: null, go: 0, by: null, patch: "", places: null, leftOut: null, ...more }) as Side
const was = (defaults: Record<string, unknown>, adapters: { id: string; strength: number }[] = []) => ({ defaults, adapters })
const run = (sides: Side[], columns: object[], more: Partial<Run> = {}): Run => ({ kind: "html", prompt: "A cat.", note: "", files: [], times: 1, way: "all", speeds: [], measured: null, temperature: null, hidden: false, order: columns.map((_, i) => i), columns: columns.map((c) => ({ model: "a", effort: "", ...c })), sides, ...more }) as Run
const of = (r: Run): Picked[] => r.order.map((at, place) => ({ run: r, who: { hidden: r.hidden }, place, ats: Array.from({ length: r.times }, (_, k) => k * r.order.length + at) }))
const say = (...runs: Run[]) => saidOf(runs.flatMap(of))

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
  expect(r).toEqual({ same: [], measured: "", scale: 0, cards: [0, 1].map(() => ({ note: "", apart: "", figures: [], outs: [{ tokens: null, verdict: null, line: [] }] })) })
})
const measured = (pack: string) => ({ cards: ["a card"], pack, release: "r1", mixed: false }), speed = (median: number) => ({ median, low: median, high: median, of: 1 })
test("an alias of another model, or of another pack: each says by what it was written, no speed is the highest; alike, nothing is said", () => {
  const two = (column: object, more: Partial<Run> = {}) => say(run([side(100), side(90)], [{}, column], { way: "measured", speeds: [speed(40), speed(50)], model: "qwen/flash-next", pack: "DQ8.gguf", measured: { ...measured("DQ8"), mixed: true }, ...more })).cards
  const notes = (cards: ReturnType<typeof two>) => cards.map((c) => c.note), best = (cards: ReturnType<typeof two>) => cards.some((c) => c.figures[0].best)
  const agnes = two({ base: "agnes-3.1-pro", pack: "agnes.gguf" }), pack = two({ pack: "IQ4_XS.gguf" }), alike = two({}, { measured: measured("DQ8") })
  expect([notes(agnes), notes(pack), notes(alike)]).toEqual([["Written by flash-next", "Written by agnes-3.1-pro"], ["Written by DQ8", "Written by IQ4_XS"], ["", ""]])
  expect([best(agnes), best(pack), best(alike)]).toEqual([false, false, true])
})
test("one alone is held against nothing: no fewest, no highest, all its settings at the card", () => {
  const one = say(run([side(100)], [{ was: was({ reasoning_effort: "high", temperature: 0.6 }) }], { way: "measured", speeds: [speed(41)], measured: measured("iq4") }))
  expect([one.same, one.cards[0].note, one.cards[0].figures.map((f) => [f.labels.at(-1), f.best]), one.scale]).toEqual([[], "High thinking, temperature 0.6", [["t/s", false], ["tokens", false]], 100])
})
test("another prompt is said at its card, and then no figure is held against another", () => {
  const mixed = say(run([side(100), side(90)], [{}, {}]), run([side(20)], [{}], { prompt: "A dog\nthat  sleeps." }), run([side(30)], [{}], { note: "Be short." }))
  expect(mixed.cards.map((c) => c.apart)).toEqual(["", "", "Other prompt: “A dog that sleeps.”", "Other instruction or files"])
  expect([mixed.scale, mixed.cards.flatMap((c) => c.figures).some((f) => f.best)]).toEqual([0, false])
  // the same one again is alike
  const alike = say(run([side(100)], [{}]), run([side(90)], [{}]))
  expect([alike.scale, alike.cards.map((c) => [c.apart, c.figures[0].best])]).toEqual([100, [["", false], ["", true]]])
})
test("speeds stand against each other only when measured on the same; one without says so", () => {
  const on = (pack: string, v: number) => run([side(100)], [{}], { way: "measured", speeds: [speed(v)], measured: measured(pack) })
  expect(say(on("iq4", 40), on("iq4", 50)).cards.map((c) => [c.apart, c.figures[0].best])).toEqual([["", false], ["", true]])
  const other = say(on("iq4", 40), on("dq8", 50), run([side(90)], [{}]))
  expect(other.cards.map((c) => [c.apart, c.figures[0].big, c.figures[0].labels[0], c.figures[0].best])).toEqual([["", "40.0", "t/s", false], ["Speed measured on dq8", "50.0", "t/s", false], ["", "–", "speed not measured", false]])
})
test("one with hidden names among others stays hidden, and no bar tells of it", () => {
  const r = say(run([side(100)], [{ was: was({ temperature: 0.6 }) }]), run([side(5)], [{ was: was({ temperature: 0.2 }) }], { hidden: true }))
  expect([r.scale, r.same, r.cards[1], r.cards[0].figures[0].best]).toEqual([0, [], { note: "", apart: "", figures: [], outs: [{ tokens: null, verdict: null, line: [] }] }, false])
})
