// Charts in a reply: the JSON that models write, read into something to draw.
import { expect, test } from "bun:test"

import { figure, HUES, readPlot, short, slices, ticks } from "../plot"

const read = (o: object) => readPlot(JSON.stringify(o))

test("a Chart.js config, a shorter one and plain rows give the same bars", () => {
  const long = read({ type: "bar", data: { labels: ["A", "B"], datasets: [{ label: "Sold", data: [3, 5] }] }, options: { plugins: { title: { display: true, text: "Shops" } } } })
  expect(long).toMatchObject([{ kind: "bar", title: "Shops", labels: ["A", "B"], series: [{ name: "Sold", values: [3, 5] }] }])
  for (const other of [{ type: "bar", labels: ["A", "B"], series: [{ name: "Sold", values: [3, 5] }] }, { type: "column", data: [{ shop: "A", Sold: 3 }, { shop: "B", Sold: "5" }] }])
    expect(read(other)).toMatchObject([{ labels: ["A", "B"], series: [{ name: "Sold", values: [3, 5] }] }])
})
test("a gap stays a gap, and series of two scales are two pictures", () => {
  expect(read({ type: "line", data: { labels: ["1", "2", "3"], datasets: [{ data: [1, null, "x"] }] } })[0].series[0].values).toEqual([1, null, null])
  const two = read({ type: "line", data: { labels: ["1"], datasets: [{ label: "a", data: [1], yAxisID: "y" }, { label: "b", data: [900], yAxisID: "y1" }] } })
  expect(two.map((p) => p.series.map((s) => s.name))).toEqual([["a"], ["b"]])
})
test("a trailing comma is forgiven, and what is wrong is said", () => {
  expect(readPlot('{"type":"pie","data":{"labels":["a",],"datasets":[{"data":[1,]}]},}')[0].kind).toBe("pie")
  for (const [bad, why] of [["{", /not valid JSON/], ["[1]", /not a JSON object/], ['{"type":"radar"}', /“radar” is not drawn/], ["{}", /type is missing/], ['{"type":"bar"}', /no numbers/], ['{"type":"scatter"}', /no points/]] as const) expect(() => readPlot(bad)).toThrow(why)
})
test("points of a scatter chart, as objects or pairs", () => {
  expect(read({ type: "scatter", data: { datasets: [{ label: "x", data: [{ x: 1, y: 2 }, [3, 4], { x: 1 }] }] } })[0].points).toEqual([[{ x: 1, y: 2, name: "" }, { x: 3, y: 4, name: "" }]])
})
test("round places on an axis hold all of it", () => {
  expect(ticks(0, 170)).toEqual([0, 50, 100, 150, 200])
  expect(ticks(0, 0)).toEqual([0, 0.25, 0.5, 0.75, 1])
  for (const [lo, hi] of [[-3, 7], [0.001, 0.0042], [0, 1e9]]) { const t = ticks(lo, hi); expect([t[0] <= lo, t.at(-1)! >= hi, t.length < 9]).toEqual([true, true, true]) }
})
test("many slices become six, and figures are short", () => {
  const s = slices(read({ type: "pie", data: { labels: Array.from({ length: 9 }, (_, i) => `n${i}`), datasets: [{ data: [9, 8, 7, 6, 5, 4, 3, 2, 1] }] } })[0])
  expect([s.length, s.at(-1)!.name, s.at(-1)!.value]).toEqual([HUES, "Other (4)", 10])
  expect([figure(1234567), short(1234567), figure(0.1 + 0.2)]).toEqual(["1,234,567", "1.2M", "0.3"])
})
