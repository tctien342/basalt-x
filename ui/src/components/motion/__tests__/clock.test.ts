import { describe, expect, test } from "bun:test"

import { nextPlace, PACE, shape, shifted, toBeat, write } from "../clock"

describe("numbers that roll", () => {
  test("a formatted number is taken apart and written back the same", () => {
    for (const text of ["2,310 tok/s", "93.4%", "–12.50 GiB".slice(1), "0", "8.2K", "of 1,024"]) {
      const s = shape(text)!
      expect(write(s, s.value)).toBe(text)
    }
  })
  test("a time, a range and a missing value do not roll", () => {
    expect(shape("3 min 5 s")).toBeNull(); expect(shape("12 to 40")).toBeNull(); expect(shape("–")).toBeNull()
  })
  test("on the way it keeps the decimals of the target", () => expect(write(shape("12.5 s")!, 3)).toBe("3.0 s"))
})

describe("a live line", () => {
  const line = Array.from({ length: 60 }, (_, i) => Math.sin(i) * 10)
  test("moved on by one or two places", () => {
    expect(shifted(line, [...line.slice(1), 5])).toBe(1)
    expect(shifted(line, [...line.slice(2), 5, 6])).toBe(2)
  })
  test("did not move, is flat, or is another line", () => {
    expect(shifted(line, line.slice())).toBe(0)
    expect(shifted(Array(60).fill(0), Array(60).fill(0))).toBe(0)
    expect(shifted(line, line.map((v) => v * 1.7 + 1))).toBe(0)
    expect(shifted(line, line.slice(1))).toBe(0)
  })
})

test("things that come in together get places in a row, later ones begin anew", () => {
  expect([nextPlace(1e6), nextPlace(1e6 + 5), nextPlace(1e6 + 90)]).toEqual([0, 1, 2])
  expect(nextPlace(1e6 + 900)).toBe(0)
})
test("the drawings of a page share their beats: every beat of a slow one is a beat of a fast one too", () => {
  for (const now of [0, 5, 12345.6, 99999]) {
    const slow = now + toBeat(now, PACE.rest)
    expect(toBeat(now, PACE.work)).toBeGreaterThan(0); expect(toBeat(now, PACE.work)).toBeLessThanOrEqual(PACE.work)
    expect(Math.abs(slow / PACE.work - Math.round(slow / PACE.work))).toBeLessThan(1e-6)
  }
})
