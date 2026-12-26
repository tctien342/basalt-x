import { expect, test } from "bun:test"

import { share } from "../same"

const copy = <T,>(v: T): T => JSON.parse(JSON.stringify(v))

test("what says the same is the old one, down to the rows", () => {
  const was = { rows: [{ id: "a", n: 1, slot: { k: [1, 2] } }, { id: "b", n: 2, slot: null }], of: 2 }
  expect(share(was, copy(was))).toBe(was)
  const now = copy(was); now.rows[1].n = 3
  const got = share(was, now)
  expect(got).toEqual(now)
  expect([got === was, got.rows === was.rows, got.rows[0] === was.rows[0], got.rows[1] === was.rows[1]]).toEqual([false, false, true, false])
})
test("a new row at the top leaves the others as they are", () => {
  const was = [{ id: "b", n: 2 }, { id: "a", n: 1 }], got = share(was, [{ id: "c", n: 3 }, ...copy(was)])
  expect(got.map((r) => r.id)).toEqual(["c", "b", "a"])
  expect([got[1] === was[0], got[2] === was[1]]).toEqual([true, true])
  expect(share(was, copy([was[1], was[0]]))).toEqual([{ id: "a", n: 1 }, { id: "b", n: 2 }])   // another order is a change
})
test("a key that went, came or lost its value is a change", () => {
  expect(share({ a: 1, b: 2 }, { a: 1 })).toEqual({ a: 1 } as never)
  expect("b" in share<object>({ a: 1 }, { a: 1, b: undefined })).toBe(true)
  expect(share([1, 2], [1])).toEqual([1])
  expect(share({ a: null }, { a: {} } as never)).toEqual({ a: {} } as never)
})
test("what is no plain data is taken as it comes", () => {
  const now = { at: new Map([[1, 2]]) }
  expect(share({ at: new Map([[1, 2]]) }, now).at).toBe(now.at)
})
