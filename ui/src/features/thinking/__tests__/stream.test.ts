import { expect, test } from "bun:test"

import { reply, row } from "../../../../dev/think-server"
import { insertsOf, NEW_REPLY, phaseCounts, phaseNow, pieces, take, type Mark, type Reply } from "../stream"

const read = (chunks: object[]) => chunks.reduce<Reply>((r, c, i) => take(r, c as never, i / 10), NEW_REPLY)
const mark = (m: Partial<Mark>): Mark => ({ kind: "insert", phase: 1, pos: 0, ...m })
const shape = (thinking: string, marks: Mark[]) => pieces(thinking, marks).map((p) => [p.kind, p.phase, p.text])

test("a whole reply: what was put in is apart from what the model wrote, and nothing is lost", () => {
  const t = row(), r = read(reply(t)), list = pieces(r.thinking, r.marks)
  const put = list.filter((p) => p.kind === "inserted").map((p) => p.text)
  // the first phase is only named: it begins with the model's words
  expect(put).toEqual(t.phases.slice(1, put.length + 1).map((p) => p.text))
  expect([list[0].kind, list[0].phase]).toEqual(["model", 0])
  expect(put.length).toBeGreaterThan(1)
  expect(list.map((p) => p.text).join("")).toBe(r.thinking)
  expect(list.some((p) => p.kind === "defer" && p.why)).toBe(true)
  expect([insertsOf(r), r.led!.thinking_tokens]).toEqual([put.length, r.thinkingTokens!])
  expect(phaseCounts(r, 4).every((c) => !c.about)).toBe(true)
})

test("the words may come with the mark, after other text in the same piece, or in the next piece", () => {
  expect(shape("One.\n\nNow the fix:\nTwo", [mark({ text: "Now the fix:\n", pos: 6 })])).toEqual([["model", 0, "One.\n\n"], ["inserted", 1, "Now the fix:"], ["model", 1, "\nTwo"]])
  expect(shape("One.\n\nNow the fix:\nTwo", [mark({ text: "Now the fix:\n", pos: 2 })])[1]).toEqual(["inserted", 1, "Now the fix:"])
  // the mark is there, the words not yet
  expect(shape("One.\n\n", [mark({ text: "Now the fix:\n", pos: 6 })])).toEqual([["model", 0, "One.\n\n"]])
  // the words came just before their mark
  expect(shape("One.\n\nNow the fix:\n", [mark({ text: "Now the fix:\n", pos: 19 })])[1]).toEqual(["inserted", 1, "Now the fix:"])
})

test("a heading that the model wrote itself begins the phase with its paragraph", () => {
  expect(shape("One.\n\nNow the fix: two", [mark({ kind: "self", text: "", pos: 18 })])).toEqual([["model", 0, "One.\n\n"], ["model", 1, "Now the fix: two"]])
})

test("the closing sentence stays in the last phase and is said to be the limit's", () => {
  expect(shape("Round.\n\nTime is up.\n", [mark({ kind: "cap", phase: 0, text: "Time is up.\n", pos: 8 })]).map((p) => p.slice(0, 2))).toEqual([["model", 0], ["closing", 0], ["model", 0]])
})

test("while it comes, a phase that ended has the server's count and the one at work an estimate", () => {
  const all = reply(row()), at = all.findIndex((c) => (c as { thinking_steer?: { kind: string } }).thinking_steer?.kind === "insert"), r = read(all.slice(0, at + 20)), [first, second, third] = phaseCounts(r, 4)
  expect([first.about, second.about, third.tokens, phaseNow(r)]).toEqual([false, true, 0, 1])
  expect(first.tokens).toBeGreaterThan(0); expect(second.tokens).toBeGreaterThan(10)
})

test("without a template the counts come from the usage", () => {
  const r = read(reply(null))
  expect(r.thinkingTokens).toBeGreaterThan(100); expect(r.answerTokens).toBeGreaterThan(10)
  expect([r.marks.length, r.led]).toEqual([0, null])
})

test("a template that was picked while the first words came: the choice is a mark, not a piece of its own", () => {
  const marks = [mark({ kind: "pick", phase: 0, name: "fix-bug", p: 0.9, at: 9, used: 9, pos: 6 }), mark({ kind: "start", phase: 0, pos: 6 }), mark({ text: "Now the fix:\n", pos: 12, at: 30, used: 30 })]
  expect(shape("One.\n\nTwo.\n\nNow the fix:\nX", marks).filter(([, , t]) => t).map(([k, p]) => [k, p])).toEqual([["model", 0], ["model", 0], ["inserted", 1], ["model", 1]])
  expect(phaseCounts({ ...NEW_REPLY, thinking: "One.\n\nTwo.\n\nNow the fix:\nX", marks }, 2)[0]).toEqual({ tokens: 30, about: false })
})
