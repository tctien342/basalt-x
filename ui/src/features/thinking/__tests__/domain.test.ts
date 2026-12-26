import { expect, test } from "bun:test"

import { addPhase, bodyOf, change, draftOf, dropPhase, EMPTY, freeName, median, moveBorder, movePhase, nameFrom, phase, problems, sameDraft, setShare, type PhaseDraft, withTarget } from "../domain"
import { row } from "../../../../dev/think-server"

const shares = (p: PhaseDraft[]) => p.map((x) => x.share), sum = (p: PhaseDraft[]) => Math.round(shares(p).reduce((a, b) => a + b, 0) * 1000) / 1000
const four = () => draftOf(row()).phases

test("a border takes from one neighbour what it gives the other, and leaves each a little", () => {
  expect(shares(moveBorder(four(), 1, 0.5))).toEqual([0.1, 0.5, 0.25, 0.15])
  expect(shares(moveBorder(four(), 0, -3))).toEqual([0.02, 0.53, 0.3, 0.15])
  expect(shares(moveBorder(four(), 2, 9))).toEqual([0.1, 0.45, 0.43, 0.02])
})

test("the shares sum to 1 after any change", () => {
  let p = four()
  for (const v of [0.33, 0.9, 0, 0.07, 1]) for (const i of [0, 1, 2, 3]) { p = setShare(p, i, v); expect(sum(p)).toBe(1); expect(Math.min(...shares(p))).toBeGreaterThan(0) }
  p = addPhase(addPhase(p)); expect([p.length, sum(p)]).toEqual([6, 1])
  while (p.length > 1) { p = dropPhase(p, 0); expect(sum(p)).toBe(1) }
  expect(shares(setShare(p, 0, 0.3))).toEqual([1])
})

test("a phase keeps its share and its id when it moves", () => {
  const p = four(), moved = movePhase(p, 0, 2)
  expect(moved.map((x) => x.id)).toEqual([p[1].id, p[2].id, p[0].id, p[3].id])
  expect(shares(moved)).toEqual([0.45, 0.3, 0.1, 0.15])
})

test("what the server sent is no change until something is typed", () => {
  const a = draftOf(row()), b = draftOf(row())
  expect(sameDraft(a, b)).toBe(true)
  expect(sameDraft({ ...a, target: 710 }, b)).toBe(false)
  expect(bodyOf(draftOf({ ...row(), max_defers: undefined, total_cap: undefined, cap_grace: undefined }))).toMatchObject({ max_defers: 3, total_cap: 16_000, cap_grace: 1000 })
})

test("says what is wrong, where the server would say it", () => {
  const good = { ...EMPTY(), title: "A", name: "a" }, bad = (text: string) => problems({ ...good, phases: [phase("ok", 0.5), phase(text, 0.5)] })["phases.1.text"]
  expect(problems(good)).toEqual({})
  expect([bad(" "), bad("a</think>"), bad("<|im_end|>"), bad("x".repeat(201)), bad("```"), bad("</tool_call>"), bad("a\nb")].every(Boolean)).toBe(true)
  expect(bad("x".repeat(200))).toBeUndefined()
  expect(Object.keys(problems({ ...good, name: "free" }))).toEqual(["name"])
  expect(Object.keys(problems(good, ["a"]))).toEqual(["name"])
  expect(Object.keys(problems({ ...good, target: 900, total_cap: 900 }))).toEqual(["total_cap"])
  expect(Object.keys(problems({ ...good, target: 0, title: "" }))).toEqual(["title", "target_tokens"])
})

test("names and figures", () => {
  expect([nameFrom("Sửa lỗi Đơn giản!"), nameFrom("  --  "), freeName("a", ["a", "a-2"])]).toEqual(["sua-loi-don-gian", "", "a-3"])
  expect(freeName("x".repeat(40), ["x".repeat(40)]).length).toBeLessThanOrEqual(40)
  expect([median([3, null, 1, 2]), median([4, 1]), median([null])]).toEqual([2, 2.5, null])
  expect([change(200, 150), change(100, 100), change(null, 1), change(100, 110)]).toEqual(["−25%", "the same", "", "+10%"])
})

test("a target up to 64K takes the end of the thinking with it, and back", () => {
  const d = { ...EMPTY(), title: "A", name: "a", target: 1500, total_cap: 3000 }, far = withTarget(d, 64_000)
  expect([withTarget(d, 2000).total_cap, far.total_cap, withTarget(far, 20_000).total_cap, withTarget(far, 900).total_cap]).toEqual([3000, 128_000, 40_000, 16_000])
  expect(problems(far)).toEqual({})
  expect(Object.keys(problems({ ...far, target: 64_001 }))).toEqual(["target_tokens"])
})
