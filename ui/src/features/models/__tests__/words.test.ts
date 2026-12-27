import { expect, test } from "bun:test"
import { differences } from "../words"

const back = (p: { text: string }[]) => p.map((x) => x.text).join("")
const changed = (p: { text: string; same: boolean }[]) => p.filter((x) => !x.same && x.text.trim()).map((x) => x.text.trim())

test("only the words that differ are marked, and no text is lost", () => {
  const a = "def merge(xs):\n    return sorted(xs)", b = "def merge(items):\n    return sorted(items)"
  const [x, y] = differences(a, b)
  expect([back(x), back(y)]).toEqual([a, b])
  expect([changed(x), changed(y)]).toEqual([["xs", "xs"], ["items", "items"]])
})
test("the same, empty and one longer", () => {
  expect(differences("a b", "a b")).toEqual([[{ text: "a b", same: true }], [{ text: "a b", same: true }]])
  expect(differences("", "a")).toEqual([[], [{ text: "a", same: false }]])
  expect(changed(differences("trời xanh", "trời xanh và đỏ")[1])).toEqual(["và đỏ"])
})
test("texts too long for the table still show their common start and end", () => {
  const a = `x ${"a ".repeat(3000)}z`, b = `x ${"b ".repeat(3000)}z`, [x] = differences(a, b)
  expect(back(x)).toBe(a)
  expect([x[0].text, x.at(-1)!.same]).toEqual(["x ", true])
})
