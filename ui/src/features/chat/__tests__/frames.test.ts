import { expect, test } from "bun:test"

import { createLine, watch } from "../frames"

test("one frame at a time gets something new to run, and one that goes gives its turn on", async () => {
  const order: string[] = [], none = { ask() {}, down() {} }, a = watch(none), b = watch(none), c = watch(none)
  const free = await a.turn()
  void b.turn().then(() => order.push("b"))
  void c.turn().then((f) => { order.push("c"); f() })
  await Promise.resolve()
  expect(order).toEqual([])
  free()
  await new Promise((r) => setTimeout(r))
  expect(order).toEqual(["b"])
  b.stop()
  await new Promise((r) => setTimeout(r))
  expect(order).toEqual(["b", "c"])
  free()                                 // a second time does nothing
  a.stop(); c.stop()
})

/** A line with a clock that is made up: `on` lets it go on, `log` is who was drawn, in order. */
function made() {
  let now = 0, hidden = false, waits: { at: number; f: () => void }[] = []
  const log: string[] = [], line = createLine({ now: () => now, after: (f, ms) => { const w = { at: now + ms, f }; waits.push(w); return w }, clear: (t) => { waits = waits.filter((w) => w !== t) }, hidden: () => hidden })
  const calm = async () => { for (let i = 0; i < 20; i++) await Promise.resolve() }
  return {
    line, log, hide(v: boolean) { hidden = v; line.next() },
    async on(ms: number) {
      const end = now + ms
      for (await calm(); ; await calm()) { const w = waits.sort((a, b) => a.at - b.at)[0]; if (!w || w.at > end) break; waits.shift(); now = Math.max(now, w.at); w.f() }
      now = end
    },
    /** A card at this place of the screen, whose drawing takes `cost` ms and that always has news. */
    card(name: string, place: number, cost = 50) {
      const row = {}, it = { pointed: false }
      let first = true
      const el = { place, closest: () => ({ matches: () => it.pointed }), compareDocumentPosition: (o: { place: number }) => (o.place > place ? 4 : 2) } as unknown as Element
      const go = async (): Promise<void> => {
        const free = await line.join(row, { first, el })
        log.push(name)
        waits.push({ at: now + cost, f: () => { first = false; free(); void go() } })
      }
      void go()
      return it
    },
  }
}

test("what grows is drawn in one round from the top of the screen, and the page has the same pace with two cards and with eighteen", async () => {
  const few = made(), many = made()
  few.card("c", 2); few.card("a", 0); few.card("b", 1)
  await few.on(40_000)
  expect(few.log.join("")).toMatch(/^cab(cab)+c?a?$/)               // the first one came alone
  for (let i = 0; i < 18; i++) many.card(String.fromCharCode(97 + i), i)
  await many.on(40_000)
  expect(many.log.slice(0, 36).join("")).toBe("abcdefghijklmnopqr".repeat(2))
  // what is not seen yet goes quicker, once for each card
  expect(many.log.length - few.log.length).toBeWithin(0, 13)
})
test("a drawing that took long makes the rest of all longer, up to a limit; one that is run by hand too", async () => {
  const drawings = async (cost: number, runs = false) => { const m = made(); if (runs) m.line.runs(1); m.card("a", 0, cost); m.card("b", 1, cost); await m.on(60_000); return m.log.length }
  const quick = await drawings(50), slow = await drawings(600), slowest = await drawings(4000)
  expect(quick).toBeGreaterThan(slow); expect(slow).toBeGreaterThan(slowest); expect(slowest).toBeGreaterThan(4)
  expect(await drawings(50, true)).toBeLessThan(quick / 2)
})
test("the one pointed at comes every other turn, and nobody is left out", async () => {
  const m = made(), cards = ["a", "b", "c", "d"].map((n, i) => m.card(n, i))
  await m.on(6000)
  cards[2].pointed = true
  const from = m.log.length + 1
  await m.on(20_000)
  const then = m.log.slice(from, from + 12).join("")
  expect(then.replace(/[^c]/g, "").length).toBeWithin(5, 8)
  for (const n of "abd") expect(then).toContain(n)
})
test("final pictures go ahead of what grows, one after another and without a rest; nothing grows on a hidden page", async () => {
  const m = made(), order: string[] = []
  m.card("a", 0); m.card("b", 1)
  await m.on(2000)
  const was = m.log.length
  for (const n of ["x", "y"]) void m.line.join({}).then((free) => { order.push(n); free() })
  await m.on(1)
  expect(order).toEqual(["x", "y"])
  expect(m.log.length).toBe(was)
  m.hide(true)
  await m.on(10_000)
  expect(m.log.length).toBeLessThanOrEqual(was + 1)
  const hidden = m.log.length
  m.hide(false)
  await m.on(1)
  expect(m.log.length).toBe(hidden + 1)
})
test("one alone, as in the chat, does not wait for the page", async () => {
  const m = made()
  m.card("a", 0, 100)
  await m.on(1000)
  expect(m.log.length).toBeWithin(9, 12)
})
