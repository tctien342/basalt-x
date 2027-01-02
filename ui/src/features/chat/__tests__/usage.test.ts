import { expect, test } from "bun:test"

import { sizeWords } from "../attach"
import { drawn, grown, type Line, type Now } from "../usage"

const now = (at: number, cpu: number, memory: number, began = 100): Now => ({ at, began, cpu, memory, processes: 3, cpus: 4, room: 1000 })
const all = (...of: Now[]): Line => of.reduce<Line | undefined>(grown, undefined)!

test("the cores are what was used since the reading before, and the first one counts from the beginning", () => {
  const line = all(now(102, 1, 100), now(103, 3, 300), now(103, 3, 300))
  expect(line.points.map((p) => [p.at, p.cores, p.memory])).toEqual([[100, 0, 0], [102, 0.5, 100], [103, 2, 300]])
})

test("another stretch of work begins anew, with no line to it; only the last minute stays", () => {
  const line = all(now(102, 1, 100), now(112, 1, 200, 110))
  expect(line.points.map((p) => [p.at, p.cores, !!p.first])).toEqual([[100, 0, true], [102, 0.5, false], [110, 0, true], [112, 0.5, false]])
  expect(drawn(line.points, "cores", 1, 60, 10)).toEqual({ line: "M48 10L50 5.5M58 10L60 5.5", area: "M48 10L50 5.5L50 10L48 10ZM58 10L60 5.5L60 10L58 10Z" })
  const long = Array.from({ length: 200 }, (_, i) => now(101 + i, i, 1)).reduce<Line | undefined>(grown, undefined)!
  expect([long.points.length, long.points[0].at]).toEqual([61, 240])
  expect(grown(line, now(5, 1, 1, 4)).points).toHaveLength(2)         // the clock of a server that began anew
})

test("the scale goes to the limit, and without one to the line's own highest; what is over the limit stays inside", () => {
  const { points } = all(now(130, 15, 500))
  expect([drawn(points, "memory", 1000, 60, 10).line, drawn(points, "memory", null, 60, 10).line, drawn(points, "memory", 250, 60, 10).line]).toEqual(["M30 10L60 5.5", "M30 10L60 2.2", "M30 10L60 1"])
})

test("sizes in words", () => expect([0, 12_300, 2.25e6, 212.4e6, 1.14e9].map(sizeWords)).toEqual(["0 B", "12 KB", "2.3 MB", "212 MB", "1.1 GB"]))
