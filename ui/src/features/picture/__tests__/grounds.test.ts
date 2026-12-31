// Backgrounds of the shared picture: what one is told, what is seen as a fault, and the list of own ones beside the server. Drawing itself needs a browser (README).
import { expect, test } from "bun:test"

import { grounds } from "../../../../dev/compare-grounds"
import type { Api } from "@/api/client"
import { atOf, demo, judged, type Fault, type Pixels } from "../ground"
import { GROUNDS } from "../grounds"
import { createOwn, moves, saidOf, type Row } from "../own"
import { script } from "../run"

const pixels = (w: number, h: number, at: (x: number, y: number) => number | [number, number]): Pixels => {
  const data: number[] = []
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const v = at(x, y), [grey, full] = Array.isArray(v) ? v : [v, 255]; data.push(grey, grey, grey, full) }
  return { data, width: w, height: h }
}
const flat = (v: number) => pixels(20, 10, () => v), words = (title: number, foot = title) => [{ name: "title", pixels: flat(title) }, { name: "foot", pixels: flat(foot) }]
const stripes = pixels(160, 100, (x) => (x % 8 < 4 ? 20 : 90)), kinds = (f: Fault[]) => f.map((x) => x.kind)

test("the same seed gives the same numbers, and it knows how far words and cards are", () => {
  const spec = demo(7, 1), a = atOf(spec), b = atOf(spec)
  expect([a.random(), a.random()]).toEqual([b.random(), b.random()])
  expect(atOf({ ...spec, seed: 8 }).random()).not.toBe(atOf(spec).random())
  expect([a.away(spec.foot[0].x + 5, spec.foot[0].y + 5), a.away(spec.foot[0].x + 5, spec.foot[0].y - 9)]).toEqual([0, 9])
  // a report without cards: words alone, and a title all the same
  const none = atOf({ ...spec, title: undefined, cards: [] })
  expect([none.near(5, 5), none.title]).toEqual([{ far: Infinity, card: 0 }, spec.foot[0]])
  expect(a.near(spec.cards[2].x - 30, spec.cards[2].y + 9)).toEqual({ far: 30, card: 2 })
})
test("it chooses the letters and says what is wrong, in words a model can act on", () => {
  expect(judged(stripes, words(20))).toEqual({ dark: true, faults: [] })
  expect(judged(pixels(160, 100, (x) => (x % 8 < 4 ? 250 : 160)), words(240)).dark).toBe(false)
  expect(kinds(judged(flat(40), words(40)).faults)).toEqual(["empty"])
  expect(kinds(judged(pixels(160, 100, (x, y) => (y < 20 ? [0, 0] : x % 8 < 4 ? 20 : 90)), words(20)).faults)).toEqual(["holes"])
  expect(kinds(judged(stripes, words(20, 240)).faults)).toEqual(["mixed"])
  expect(kinds(judged(stripes, words(130)).faults)).toEqual(["contrast"])
  expect(kinds(judged(pixels(160, 100, (x) => (x % 8 < 4 ? 20 : 28)), words(20)).faults)).toEqual(["faint"])
  const bare = judged(pixels(160, 100, (x, y) => (y < 8 ? x : 20)), words(20)).faults
  expect(kinds(bare)).toEqual(["bare"])
  expect(bare[0].text).toContain("at the bottom")
})
test("a program runs one line further down, without the names of the page", () => {
  const lines = script("// one\nfunction ground() {}", demo(1, 1)).split("\n")
  expect(lines[1]).toBe("// one")
  const run = (code: string) => (new Function("self", "OffscreenCanvas", "postMessage", script(code, demo(1, 1))) as (...a: unknown[]) => void)
  const out: unknown[] = [], Canvas = class { getContext() { return { scale() {} } } transferToImageBitmap() { return "picture" } }, before = Math.random
  try { run("function ground(x, at) { return { accent: [typeof fetch, typeof document, typeof self, Math.random() === at.random()].join() } }")({}, Canvas, (m: { accent: string }) => out.push(m.accent)) } finally { Math.random = before }
  expect(out).toEqual(["undefined,undefined,undefined,false"])
})
test("every ground of the house has a name of its own", () => { expect(new Set(GROUNDS.map((g) => g.id)).size).toBe(GROUNDS.length); expect(new Set(GROUNDS.map((g) => g.name)).size).toBe(GROUNDS.length); expect(GROUNDS.length).toBeGreaterThanOrEqual(17) })

/** The made-up server behind the store; `faults`: what is seen in each picture, one after the other. */
function made(faults: Fault[][] = [], options = {}) {
  const handle = grounds(options), asked: string[] = [], ask = async (path: string, body?: object) => { asked.push(`${path}${body ? ` ${JSON.stringify(body)}` : ""}`); const r = (await handle(`/v1/grounds${path}`, body && { method: "POST", body: JSON.stringify(body) }))!, said = await r.json(); if (!r.ok) throw Object.assign(new Error(said.error.message), { status: r.status }); return said }
  const client = { grounds: { list: () => ask(""), get: (id: string) => ask(`/${id}`), version: (id: string, n: number) => ask(`/${id}/versions/${n}`), write: (b: object) => ask("", b), setting: (b: object) => ask("/setting", b), act: (id: string, verb: string, b: object = {}) => ask(`/${id}/${verb}`, b) } } as unknown as Pick<Api, "grounds">
  const own = createOwn({ client, every: { moving: 1, still: 1 }, paint: async () => ({ picture: { close() {} } as ImageBitmap, dark: true, faults: faults.shift() ?? [] }) })
  const until = async (of: () => unknown) => { for (let i = 0; i < 400 && !of(); i++) await new Promise((r) => setTimeout(r, 2)); expect(of()).toBeTruthy() }
  return { own, asked, until }
}
const bad: Fault = { kind: "contrast", text: "Too light for light letters." }

test("a new one is written, looked at and mended until nothing is wrong", async () => {
  const { own, asked, until } = made([[bad]]), end = own.watch()
  await own.write("Boats", null, "", 3)
  await until(() => own.get().rows?.[0]?.version === 2 && !own.get().rows![0].look)
  const seen = asked.filter((a) => a.includes("/seen"))
  expect(seen).toEqual([`/g1/seen {"version":1,"faults":[${JSON.stringify(bad)}]}`, '/g1/seen {"version":2,"faults":[]}'])
  expect(own.get().rows![0]).toMatchObject({ state: "done", mended: 1, tries: 3 })
  end()
})
test("when the tries are used up it says so, keeps its picture, and goes on when asked", async () => {
  const { own, until } = made([[bad], [bad]]), end = own.watch()
  await own.write("Boats", null, "", 1)
  await until(() => own.get().rows?.[0]?.state === "failed")
  expect(own.get().rows![0].version).toBe(2)
  await own.mend("g1")
  await until(() => own.get().rows?.[0]?.state === "done" && !own.get().rows![0].look)
  end()
})
test("what the server found itself is not looked for and told a second time", async () => {
  const row = { id: "g1", state: "failed", version: 1, look: true, changed: 1 }, version = { number: 1, sound: false, faults: [bad], seen: false }, told: object[] = []
  let drawn = 0
  const act = (_: string, verb: string, b: object) => { told.push({ verb, ...b }); row.look = false; return Promise.resolve({ ...row, code: "x", versions: [version] }) }
  const own = createOwn({ client: { grounds: { list: () => Promise.resolve({ grounds: [{ ...row }], seq: told.length, setting: null }), get: () => Promise.resolve({ ...row, code: "x", versions: [version] }), act } } as unknown as Pick<Api, "grounds">, every: { moving: 1, still: 1 }, paint: async () => { drawn++; throw new Error("not asked for") } }), end = own.watch()
  for (let i = 0; i < 100 && !told.length; i++) await new Promise((r) => setTimeout(r, 2))
  end()
  expect(told).toEqual([{ verb: "seen", version: 1, faults: [] }])
  expect(drawn).toBe(0)
})
test("one choice for all is kept on the server, and an alias that is gone is told", async () => {
  const { own, asked, until } = made([], { gone: true }), end = own.watch()
  await until(() => own.get().setting)
  expect(own.get().setting).toMatchObject({ alias: "flash-painter", writer: "flash-base", gone: true })
  await own.setAll({ alias: "flash-coder" })
  expect(own.get().setting).toMatchObject({ alias: "flash-coder", gone: false })
  expect(asked).toContain('/setting {"alias":"flash-coder"}')
  end()
})
test("nobody looks: nothing is asked; a server without backgrounds is asked once", async () => {
  const { own, asked, until } = made(), end = own.watch()
  await until(() => own.get().rows)
  end(); await new Promise((r) => setTimeout(r, 10)); const n = asked.length; await new Promise((r) => setTimeout(r, 20))
  expect(asked.length).toBe(n)
  let calls = 0
  const none = createOwn({ client: { grounds: { list: () => { calls++; return Promise.reject(Object.assign(new Error("no"), { status: 404 })) } } } as unknown as Pick<Api, "grounds">, every: { moving: 1, still: 1 } }), stop = none.watch()
  await new Promise((r) => setTimeout(r, 20)); stop()
  expect([calls, none.get().absent]).toEqual([1, true])
})
test("what is said of one that is on its way", () => {
  const row = { state: "mending", why: null, mended: 2, tries: 5, written: 0, thought: 0, version: 1 } as Row
  expect([saidOf(row), saidOf({ ...row, why: "hand" }), saidOf({ ...row, state: "writing", thought: 9 }), saidOf({ ...row, state: "done" })]).toEqual(["Mending, 2 of 5", "Paused with the comparisons", "Thinks", ""])
  expect([moves(row), moves({ state: "failed" })]).toEqual([true, false])
})
