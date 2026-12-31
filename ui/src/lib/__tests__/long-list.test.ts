import { describe, expect, it } from "bun:test"

import { joined, rangeFor, rowAt, topsOf } from "../long-list"

const keys = Array.from({ length: 1000 }, (_, i) => String(i)), tops = topsOf(keys, new Map([["1", 100]]), 50)

describe("the rows of a long list", () => {
  it("stand below each other: a guess until they were measured", () => expect([tops[1], tops[2], tops[3], tops[1000]]).toEqual([50, 150, 200, 50050]))
  it("are found by their height, also outside of all", () => expect([-5, 0, 149, 150, 1e9].map((y) => rowAt(tops, y))).toEqual([0, 0, 1, 2, 999]))
  it("are drawn near the view only, and not anew for every bit of it", () => {
    const at = rangeFor(tops, 10_000, 11_000, [0, 0], 400)
    expect(at[1] - at[0]).toBeLessThan(45)
    expect(tops[at[0]]).toBeLessThanOrEqual(9600)
    expect(tops[at[1]]).toBeGreaterThanOrEqual(11_400)
    expect(rangeFor(tops, 10_050, 11_050, at, 400)).toBe(at)
    expect(rangeFor(tops, 12_000, 13_000, at, 400)).not.toBe(at)
    expect(rangeFor(topsOf([], new Map(), 50), 0, 500, at, 400)).toEqual([0, 0])
  })
})

describe("a list that goes on", () => {
  const rows = (...ns: number[]) => ns.map((n) => ({ id: `r${n}`, n })), at = (r: { n: number }) => r.n, ids = (all: { n: number }[]) => all.map((r) => r.n)
  it("keeps the older rows behind the newest", () => expect(ids(joined(rows(5, 4, 3, 2, 1), rows(6, 5, 4), true, at))).toEqual([6, 5, 4, 3, 2, 1]))
  it("has no hole: when the two do not meet, the older ones go", () => expect(ids(joined(rows(3, 2, 1), rows(9, 8, 7), true, at))).toEqual([9, 8, 7]))
  it("ends where the server's ends", () => expect(ids(joined(rows(3, 2, 1), rows(3), false, at))).toEqual([3]))
})
