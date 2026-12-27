/** The Profile view without React: shares of a token, the sentence, comparing, the copied text, spans to pixels and the playhead. */
import { afterEach, expect, test } from "bun:test"

import type { ProfileResult, ProfileSample } from "@/api/types"
import { advance, byRows, compare, cost, CROSS_MS, drafts, idle, keep, KEEP, layerAt, layerStarts, loadKept, mainPoint, rowsOf, signedMs, spanAt, spanNear, split, stepLayer, textOf, ticks, toMs, toX, viewAt, viewsOf } from "../profile-data"

const r: ProfileResult = {
  at: 1000, model: "code-lead", expert_mode: "code", adapters: ["ucen"], windows: 64, rows: 5, tokens: 4, drafted: 4, ms: 40,
  lanes: [{ id: "gpu0", name: "RTX 5060 Ti", busy: 28, wait: 10 }, { id: "gpu1", name: "RTX 3090", busy: 12, wait: 0 }, { id: "cpu", name: "CPU", busy: 16, wait: 0 }, { id: "ssd", name: "SSD", busy: 1, wait: 0, reads: 31, mib: 1.4, copies_mib: 12.3 }],
  stages: [{ id: "mixer", lane: "gpu0", ms: 20, path: true }, { id: "wait", lane: "gpu0", ms: 10, path: true }, { id: "draft", lane: "gpu0", ms: 8, path: true }, { id: "upkeep", lane: "cpu", ms: 2, path: true }, { id: "cpu", lane: "cpu", ms: 14, path: false }, { id: "experts1", lane: "gpu1", ms: 12, path: false }],
  layers: [], wait_for: { gpu1: 4, cpu: 6 }, by_rows: [{ rows: 6, windows: 50, ms: 42, tokens: 5 }, { rows: 1, windows: 9, ms: 20, tokens: 1 }, { rows: 3, windows: 0, ms: 0, tokens: 0 }],
}
afterEach(() => localStorage.clear())

test("one output token is the window shared by the tokens it wrote; no tokens, no figure", () => {
  expect([cost(r, r.ms, "token"), cost(r, r.ms, "window"), cost({ tokens: 0 }, 40, "token"), cost(r, undefined, "window")]).toEqual([10, 40, null, null])
  expect(idle(r, r.lanes[0])).toBe(2)
  expect(byRows(r)).toEqual([{ rows: 1, windows: 9, ms: 20 }, { rows: 6, windows: 50, ms: 8.4 }])
  expect(drafts(r)).toEqual({ tried: 4, kept: 3, lost: 1, drafting: 2, without: { ms: 20, windows: 9, times: 2 } })
  expect(drafts({ ...r, by_rows: [] })!.without).toBeNull()
  expect(drafts({ ...r, drafted: undefined })).toBeNull()
})

test("the steps that add up are apart from what runs beside them, also when the server does not say which is which", () => {
  const { path, beside } = split(r.stages)
  expect(path.map((s) => s.id)).toEqual(["mixer", "wait", "draft", "upkeep"])
  expect(path.reduce((a, s) => a + s.ms, 0)).toBe(r.ms)
  expect(beside.map((s) => s.id)).toEqual(["cpu", "experts1"])
  expect(split(r.stages.map(({ path: _, ...s }) => s)).beside.map((s) => s.id)).toEqual(["cpu", "experts1"])
})

test("the sentence says who the main card waits for", () => {
  expect(mainPoint(r)).toBe("The main card works 70% of the time and waits 25%: 15% for the CPU, 10% for the second card. The largest step is “Mixer” with 50%.")
  expect(mainPoint({ ...r, wait_for: undefined })).toStartWith("The main card works 70% of the time and waits 25% for the second card and the CPU.")
  expect(mainPoint({ ...r, wait_for: {}, stages: r.stages.filter((s) => s.id !== "wait"), lanes: [{ ...r.lanes[0], wait: 0.1 }] })).toContain("and hardly waits.")
  expect(mainPoint({ ...r, lanes: [] })).toBe("")
})

test("two results are compared for a token of each, by lane and by step, the largest change first", () => {
  const now = { ...r, at: 2000, tokens: 5, stages: [...r.stages.filter((s) => s.id !== "draft").map((s) => (s.id === "wait" ? { ...s, ms: 25 } : s)), { id: "new-step", lane: "gpu0", ms: 5 }] }
  const c = compare(now, r, "token")
  expect([c.total.was, c.total.now, c.total.diff]).toEqual([10, 8, -2])
  expect(c.stages.map((s) => [s.name, s.was, s.now, s.diff]).slice(0, 3)).toEqual([["Waiting for the others", 2.5, 5, 2.5], ["Drafting", 2, null, -2], ["Mixer", 5, 4, -1]])
  expect(c.stages.find((s) => s.name === "new-step")).toMatchObject({ was: null, now: 1, diff: 1 })
  expect(c.lanes.map((l) => l.name)).toEqual(["Main card, works", "Main card, waits", "Second card, works", "CPU, works", "SSD, works"])
  expect(compare(now, r, "window").stages[0]).toMatchObject({ name: "Waiting for the others", diff: 15 })
  expect([signedMs(1.234), signedMs(-0.5), signedMs(-0.001), signedMs(null)]).toEqual(["+1.23", "−0.50", "0.00", "–"])
})

test("the last eight results stay in the browser, without the window; broken ones are left out", () => {
  let list: ProfileResult[] = []
  for (let i = 1; i <= KEEP + 2; i++) list = keep(list, { ...r, at: i, sample: { ms: 1, rows: 1, tokens: 1, spans: [] } })
  list = keep(list, { ...r, at: 10 })
  expect(list.map((x) => x.at)).toEqual([10, 9, 8, 7, 6, 5, 4, 3])
  expect(loadKept()).toEqual(list)
  expect("sample" in list[1]).toBe(false)
  localStorage.setItem("basalt.profile", JSON.stringify([null, { at: 1 }, list[0]]))
  expect(loadKept()).toHaveLength(1)
  localStorage.setItem("basalt.profile", "{")
  expect(loadKept()).toEqual([])
})

test("the copied text is a table in columns, for a token or a window, with the comparison", () => {
  const text = textOf(r, "token", { ...r, at: 500, ms: 48 }), lines = text.split("\n")
  expect(lines[0]).toStartWith("Profile of code-lead, expert list code, with ucen, ")
  expect(lines[1]).toBe("10.00 ms a token, 100.0 tokens a second. A window: 40.0 ms, 5.0 rows, 4.0 tokens")
  expect(lines[2]).toBe("Drafts a window: 4.0 tried, 3.0 kept, 1.0 thrown away. Drafting: 2.00 ms a token. Without drafts: 20.0 ms a token (9 windows)")
  const mixer = lines.find((l) => l.startsWith("Mixer"))!, together = lines.find((l) => l.startsWith("Together"))!
  expect(mixer).toMatch(/^Mixer +Main card +5\.00 +50\.0%$/)
  expect(together).toMatch(/^Together +10\.00 +100\.0%$/)
  expect(mixer.length).toBe(together.length)
  expect(text.indexOf("Beside these steps")).toBeLessThan(text.indexOf("Routed experts, CPU"))
  expect(lines.find((l) => l.startsWith("One output token"))).toMatch(/12\.00 +10\.00 +−2\.00$/)
  expect(textOf(r, "window")).toMatch(/Mixer +Main card +20\.00 +50\.0%/)
  expect(textOf(r, "window")).not.toContain("Compared with")
})

const sample: ProfileSample = { ms: 10, rows: 2, tokens: 2, spans: [
  ["ssd", "ngram", -1, 0, 0.5], ["gpu0", "ngram_wait", -1, 0, 1], ["gpu0", "mixer", 0, 1, 2], ["cpu", "cpu", 0, 1.8, 3], ["gpu0", "wait", 0, 2, 3], ["gpu0", "mixer", 1, 3, 4.5], ["gpu0", "router", 1, 4.5, 5], ["gpu0", "mixer", 2, 5, 7], ["gpu0", "odd", -1, 7, 8], ["gpu0", "head", -1, 8, 8]] }

test("a line for each lane, and one for each step of a lane with several; unknown lanes and steps are kept", () => {
  const { rows, height } = rowsOf({ ...sample, spans: [...sample.spans, ["npu", "x", -1, 1, 2]] }, r.lanes)
  expect(rows.map((x) => x.key)).toEqual(["gpu0", "gpu0 mixer", "gpu0 router", "gpu0 wait", "gpu0 ngram_wait", "gpu0 odd", "gpu1", "cpu", "ssd", "npu"])
  for (let i = 1; i < rows.length; i++) expect(rows[i].y).toBeGreaterThanOrEqual(rows[i - 1].y + rows[i - 1].h)
  expect(height).toBe(rows.at(-1)!.y + rows.at(-1)!.h)
})

test("time to pixels and back, in the whole window and in a part of it", () => {
  expect([toX([0, 10], 500, 2.5), toX([4, 6], 500, 5), toMs([4, 6], 500, 250), toMs([4, 6], 500, -20), toMs([4, 6], 500, 900)]).toEqual([125, 250, 5, 4, 6])
  expect(ticks([0, 10], 500)).toEqual([0, 2, 4, 6, 8, 10])
  expect(ticks([4.1, 5.1], 300)).toEqual([4.2, 4.4, 4.6, 4.8, 5])
})

test("what goes on at a moment, and the nearest span for a pointer that is a little off", () => {
  const main = rowsOf(sample, r.lanes).rows[0].spans
  expect([spanAt(main, 2)?.stage, spanAt(main, 1.999)?.stage, spanAt(main, 9)]).toEqual(["wait", "mixer", undefined])
  expect([spanNear(main, 8.1, 0.2)?.stage, spanNear(main, 9, 0.2)]).toEqual(["odd", undefined])
})

test("layers: where the playhead is, the next and the one before, and the views of some layers", () => {
  const layers = layerStarts(sample)
  expect(layers).toEqual({ starts: [{ layer: 0, from: 1 }, { layer: 1, from: 3 }, { layer: 2, from: 5 }], end: 7 })
  expect([0.5, 1, 4, 6.9, 7].map((t) => layerAt(layers, t))).toEqual([-1, 0, 1, 2, -1])
  expect([[0, 1], [1, 1], [6, 1], [7, 1], [6, -1], [5, -1], [0, -1]].map(([t, by]) => stepLayer(layers, t, by as 1 | -1))).toEqual([1, 3, 7, 7, 5, 3, 0])
  expect(viewsOf(10, layers, 0)).toEqual([[0, 10]])
  expect(viewsOf(10, layers, 2)).toEqual([[0, 1], [1, 5], [5, 7], [7, 10]])
  expect([0, 1, 9.99, 10].map((t) => viewAt(viewsOf(10, layers, 2), t))).toEqual([0, 1, 3, 3])
})

test("the playhead crosses what is shown in eight seconds, begins again at the end and does not jump after a pause", () => {
  let t = 0, frames = 0
  do { t = advance(t, 16, [0, 40], 40); frames++ } while (t > 0)
  expect(Math.abs(frames * 16 - CROSS_MS)).toBeLessThan(40)
  expect(advance(4, 80, [4, 8], 40)).toBeCloseTo(4.04)
  expect(advance(4, 60_000, [0, 40], 40)).toBe(advance(4, 100, [0, 40], 40))
})
