// The order of the aliases, by hand: dragged or with the keys, on the page and in the form, and all that follows it.
import { afterEach, beforeEach, expect, mock, test } from "bun:test"
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { MemoryRouter, Route, Routes } from "react-router"

import { EngineProvider } from "@/app/engine"
import { TooltipProvider } from "@/components/ui/tooltip"
import type { Compare } from "../store"
import { server, settle } from "./server"

Object.assign(globalThis, { ResizeObserver: class { observe() {} unobserve() {} disconnect() {} }, IntersectionObserver: class { observe() {} unobserve() {} disconnect() {} } })
const real = await import("../store")
let now = real.createCompare({ client: server().client })
const { useSyncExternalStore } = await import("react")
mock.module("../store", () => ({
  ...real, compare: new Proxy({}, { get: (_, k) => now[k as keyof typeof now] }),
  useCompare: <T,>(read: (s: Compare) => T) => useSyncExternalStore(now.subscribe, () => read(now.get())),
}))
const { default: ComparePage } = await import("../index"), { whosOf } = await import("../Column")

// a page with sizes: each thing that can be dragged is 100 wide, stands where its order says, 10 from the next, and is shifted by its transform; their list is as large as all of them. `wraps`: so many in a row.
let wraps = 99
const rect = HTMLElement.prototype.getBoundingClientRect
HTMLElement.prototype.getBoundingClientRect = function (this: HTMLElement) {
  const many = new Set([...this.children].map((x) => (x as HTMLElement).dataset?.item).filter(Boolean)).size
  if (many) return new DOMRect(0, 0, Math.min(many, wraps) * 110 - 10, Math.ceil(many / wraps) * 110 - 10)
  if (this.dataset.item === undefined) return rect.call(this)
  const [, x = 0, y = 0] = /translate\((-?[\d.]+)px, (-?[\d.]+)px\)/.exec(this.style.transform)?.map(Number) ?? [], n = Number(this.style.order)
  return new DOMRect((n % wraps) * 110 + x, Math.floor(n / wraps) * 110 + y, 100, 100)
}
beforeEach(() => { localStorage.clear(); wraps = 99 })
afterEach(cleanup)
const holds = (check: () => void) => waitFor(check, { timeout: 4000 }), frames = () => act(async () => { await settle(200) })
const regions = () => screen.getAllByRole("region").sort((a, b) => order(a) - order(b)).map((r) => r.getAttribute("aria-label")), order = (r: HTMLElement) => Number(r.closest<HTMLElement>("[data-item]")!.style.order)
const press = (name: string | RegExp) => fireEvent.click(screen.getAllByRole("button", { name })[0])
const grip = (name: string, at = 0) => screen.getAllByRole("button", { name: `Move ${name}` })[at]
const pointer = (type: string, on: Element | Window, x: number, y = 5, more: object = {}) => act(async () => { fireEvent(on as Element, new PointerEvent(type, { bubbles: true, cancelable: true, clientX: x, clientY: y, pointerId: 1, isPrimary: true, button: 0, pointerType: "mouse", ...more })) })
async function drag(what: Element, from: number, to: number, y: [number, number] = [5, 5], more = {}) { await pointer("pointerdown", what, from, y[0], more); await pointer("pointermove", window, to, y[1], more); await frames() }
const drop = async (x: number, y = 5, more = {}) => { await pointer("pointerup", window, x, y, more); await frames() }
type Spec = Parameters<ReturnType<typeof server>["add"]>[0]
async function open({ over = true, models = ["m-base", "m-coder", "m-writer"], ...spec }: Partial<Spec> & { over?: boolean; models?: string[] } = {}) {
  const s = server(), c = now = real.createCompare({ client: s.client, again: 5 }), id = s.add({ prompt: "Why?", kind: "text", aliases: models.map((model) => ({ model })), ...spec })
  await c.open()
  const end = (n: number) => { s.say(id, n, `words ${n}`); s.end(id, n, { thinking: 5, answer: 10 + n }) }
  if (over) s.get(id)!.answers.forEach((a) => end(a.n))
  const page = () => render(<MemoryRouter initialEntries={[`/compare/${id}`]}><TooltipProvider><EngineProvider><Routes><Route path="/compare/:id?" element={<ComparePage />} /></Routes></EngineProvider></TooltipProvider></MemoryRouter>)
  page()
  await holds(() => expect(screen.getAllByRole("region").length).toBe(models.length * (spec.repeats ?? 1)))
  return { s, c, id, end, page }
}

test("with the keys: it moves, keeps the focus, says where it is, stays at the ends, and is there again after a reload", async () => {
  const { s, c, id, page } = await open(), boxes = screen.getAllByRole("region").map((r) => r.parentElement!)
  grip("coder").focus()
  fireEvent.keyDown(grip("coder"), { key: "ArrowLeft" })
  expect([regions(), c.get().run!.order]).toEqual([["coder", "base", "writer"], [1, 0, 2]])
  expect(document.activeElement).toBe(grip("coder"))
  expect(document.body.textContent).toContain("Moved to place 1 of 3")
  fireEvent.keyDown(grip("coder"), { key: "ArrowLeft" })
  fireEvent.keyDown(grip("coder"), { key: "ArrowRight", altKey: true })
  expect(regions()).toEqual(["coder", "base", "writer"])
  // no column was moved in the page: a frame in it would have begun anew
  expect(screen.getAllByRole("region").map((r) => r.parentElement!)).toEqual(boxes)
  cleanup()
  now = real.createCompare({ client: s.client, again: 5 })
  await now.open()
  page()
  await holds(() => expect(regions()).toEqual(["coder", "base", "writer"]))
  expect(now.get().run!.id).toBe(id)
})
test("dragged by its head with the mouse: the others make room, and it is the order when it is let go; Esc takes it back", async () => {
  const { c } = await open(), head = within(screen.getByRole("region", { name: "base" })).getByText("base")
  await drag(head, 20, 150)
  expect([regions(), c.get().run!.order]).toEqual([["coder", "base", "writer"], [0, 1, 2]])          // seen, not yet so
  const box = screen.getByRole("region", { name: "base" }).parentElement!
  expect([box.dataset.held, box.getBoundingClientRect().left]).toEqual(["", 130])                     // it is where the pointer has it
  await pointer("pointermove", window, 400); await frames()
  expect([regions(), box.getBoundingClientRect().left]).toEqual([["coder", "writer", "base"], 220])    // and not beyond the last place
  await act(async () => { fireEvent.keyDown(window, { key: "Escape" }) })
  expect([regions(), box.dataset.held, box.style.transform]).toEqual([["base", "coder", "writer"], undefined, ""])
  await drag(head, 20, 400)
  await drop(400)
  expect([regions(), c.get().run!.order, box.style.transform]).toEqual([["coder", "writer", "base"], [1, 2, 0], ""])
  // let go at once, before the others had made room
  await pointer("pointerdown", grip("base"), 225); await pointer("pointermove", window, 5); await pointer("pointerup", window, 5)
  expect(regions()).toEqual(["base", "coder", "writer"])
})
test("a finger takes only the grip, a button in the head is a button, and a browser that scrolls instead ends it", async () => {
  const { c } = await open(), finger = { pointerType: "touch" }, head = within(screen.getByRole("region", { name: "base" })).getByText("base")
  await drag(head, 20, 400, [5, 5], finger); await drop(400, 5, finger)
  await drag(within(screen.getByRole("region", { name: "base" })).getByRole("button", { name: "Copy text" }), 20, 400); await drop(400)
  await drag(grip("base"), 5, 400, [5, 5], finger); await pointer("pointercancel", window, 400, 5, finger)
  expect([regions(), c.get().run!.order]).toEqual([["base", "coder", "writer"], [0, 1, 2]])
  await drag(grip("base"), 5, 400, [5, 5], finger); await drop(400, 5, finger)
  expect(regions()).toEqual(["coder", "writer", "base"])
})
test("while it is held the browser neither selects text nor drags a selection of its own; before and after it may", async () => {
  await open()
  const taken = (type: string) => { const e = new Event(type, { bubbles: true, cancelable: true }); document.body.dispatchEvent(e); return e.defaultPrevented }, both = () => ["selectstart", "dragstart"].map(taken)
  expect(both()).toEqual([false, false])
  await pointer("pointerdown", grip("base"), 5)
  expect(both()).toEqual([true, true])
  await pointer("pointermove", window, 250); expect(both()).toEqual([true, true])
  // and nothing has a transition then, which would make each place that is measured an old one
  const moving = () => [...document.querySelectorAll<HTMLElement>("[data-item]")].filter((e) => e.querySelector("section")).map((e) => e.style.transition)
  expect(moving()).toEqual(["none", "none", "none"])
  await drop(250)
  expect(moving().join("")).toBe("")
  expect([both(), regions()]).toEqual([[false, false], ["coder", "writer", "base"]])
})
test("in rows: down and up to the place it is over", async () => {
  const { c } = await open({ models: ["m-base", "m-coder", "m-writer", "m-agent"] })
  wraps = 2
  await drag(grip("base"), 5, 8, [5, 112]); await drop(8, 112)
  expect(c.get().run!.order).toEqual([1, 2, 0, 3])
  await drag(grip("agent"), 115, 112, [115, 8]); await drop(112, 8)
  expect(c.get().run!.order).toEqual([1, 3, 2, 0])
})
test("several answers: all of an alias go together, also in the view of one round, and each stays its own", async () => {
  const { c } = await open({ repeats: 3 })
  await drag(grip("writer"), 225, 5); await drop(5)
  expect(regions()).toEqual([1, 2, 3].flatMap((r) => ["writer", "base", "coder"].map((n) => `${n}, answer ${r}`)))
  expect(c.get().run!.sides.map((x) => x.text)).toEqual(Array.from({ length: 9 }, (_, n) => `words ${n}`))
  within(screen.getByRole("region", { name: "writer, answer 2" })).getByText("words 5")
  fireEvent.click(within(screen.getByRole("group", { name: "Which answers" })).getByText("2"))
  expect(regions()).toEqual(["writer", "base", "coder"])
  within(screen.getByRole("region", { name: "writer" })).getByText("words 5")
})
test("while answers are written it goes on; an alias that comes is the last, and lets go what is dragged", async () => {
  const { s, c, id, end } = await open({ over: false })
  fireEvent.keyDown(grip("writer"), { key: "ArrowLeft" })
  await drag(grip("base"), 5, 400)
  end(1)
  await holds(() => expect(screen.getByRole("region", { name: "coder" }).textContent).toContain("words 1"))
  expect(regions()).toEqual(["writer", "coder", "base"])
  const boxes = screen.getAllByRole("region").map((r) => r.parentElement!)
  await act(async () => { await c.extend([{ model: "m-agent", effort: "" }]) })
  await holds(() => expect(regions()).toEqual(["base", "writer", "coder", "agent"]))
  expect(screen.getAllByRole("region").map((r) => r.parentElement!).slice(0, 3)).toEqual(boxes)
  await drop(400)
  expect([c.get().run!.order, s.get(id)!.columns.map((x) => x.model)]).toEqual([[0, 2, 1, 3], ["m-base", "m-coder", "m-writer", "m-agent"]])
})
test("what follows it: who stands where in the large view and the picture, Run again, Edit as new, the history", async () => {
  const { s, c, id } = await open()
  act(() => c.arrange([2, 0, 1]))
  expect(whosOf(c.get().run!, c.get().models!).map((w) => [w.name, w.place])).toEqual([["writer", 0], ["base", 1], ["coder", 2]])
  press("Open large")
  const dialog = screen.getByRole("dialog"), title = () => within(dialog).getByRole("heading").textContent
  fireEvent.keyDown(dialog, { key: "ArrowLeft" })
  const before = title()
  fireEvent.keyDown(dialog, { key: "ArrowRight" })
  expect([before, title()]).toEqual(["coder", "writer"])                          // from the first one round to the last
  press("Close")
  expect(c.orderOf(id, 3)).toEqual([2, 0, 1])
  press("Queue and history")
  await holds(() => expect(screen.getAllByTitle("m-writer, m-base, m-coder").length).toBeGreaterThan(0))
  press("Close")
  press("Edit as new")
  expect(c.get().picks.map((p) => p.model)).toEqual(["m-writer", "m-base", "m-coder"])
  press("Cancel")
  press("Run again")
  await holds(() => expect(c.get().run!.id).not.toBe(id))
  expect([s.get(c.get().run!.id)!.columns.map((x) => x.model), c.get().run!.order]).toEqual([["m-writer", "m-base", "m-coder"], [0, 1, 2]])
})
test("hidden names: dragging tells nothing, nor does what follows; the names come back where the columns stand", async () => {
  const { c, id, s } = await open()
  act(() => c.arrange([2, 0, 1]))
  press("Hide names")
  const mixed = [...c.get().run!.order]
  // the tab key goes through them as they stand, not as they were asked
  expect(screen.getAllByRole("region").map(order)).toEqual([0, 1, 2])
  fireEvent.keyDown(grip("Alias C"), { key: "ArrowLeft" })
  const mine = [mixed[0], mixed[2], mixed[1]]
  expect([c.get().run!.order, regions()]).toEqual([mine, ["Alias A", "Alias B", "Alias C"]])
  expect(document.activeElement === document.body || !/base|coder|writer/.test(document.activeElement!.outerHTML)).toBe(true)
  expect(c.orderOf(id, 3)).toEqual([0, 1, 2])
  press("Edit as new")
  expect(c.get().picks.map((p) => p.model)).toEqual(["m-base", "m-coder", "m-writer"])
  press("Cancel")
  press("Show names")
  expect(regions()).toEqual(mine.map((i) => ["base", "coder", "writer"][i]))
  press("Hide names")
  await act(async () => { await c.repeat() })
  expect(s.get(c.get().run!.id)!.columns.map((x) => x.model)).toEqual(["m-base", "m-coder", "m-writer"])
})
test("on a phone the tabs over the column are dragged, or moved with the keys; a tap still goes there", async () => {
  const { c } = await open(), tabs = screen.getByRole("group", { name: "Columns" }), tab = (name: string) => within(tabs).getByRole("button", { name }), went: string[] = []
  Element.prototype.scrollIntoView = function (this: HTMLElement) { went.push(this.dataset.item ?? "") }
  fireEvent.keyDown(tab("writer"), { key: "ArrowLeft" })
  expect(c.get().run!.order).toEqual([0, 2, 1])
  await frames()
  went.length = 0
  const finger = { pointerType: "touch" }
  await drag(tab("base"), 50, 400, [5, 5], finger); await drop(400, 5, finger)
  expect([c.get().run!.order, went]).toEqual([[2, 1, 0], ["0"]])                                     // the one that was looked at stays in sight
  fireEvent.click(tab("coder"))
  expect(went).toEqual(["0", "1"])
})
test("in the form: chips are dragged and moved, each with its level, also the same alias twice; only another order is no reason to add", async () => {
  const { s, c, id } = await open({ models: ["m-base", "m-coder"] })
  press("Edit as new")
  act(() => { c.add("m-base"); c.pick(2, { effort: "none" }) })
  const list = screen.getByRole("list", { name: "Aliases" }), chips = () => within(list).getAllByRole("listitem").sort((a, b) => order(a) - order(b)).map((x) => x.textContent)
  const offer = () => screen.queryByRole("button", { name: /^Only add/ })
  expect(chips()).toEqual(["baseUsual", "coderUsual", "baseNo thinking"])
  const last = within(list).getAllByRole("button", { name: "Move base" })[1]
  last.focus()
  fireEvent.keyDown(last, { key: "ArrowLeft" }); fireEvent.keyDown(last, { key: "ArrowLeft" })
  expect([chips(), document.activeElement]).toEqual([["baseNo thinking", "baseUsual", "coderUsual"], last])
  expect(c.get().picks).toEqual([{ model: "m-base", effort: "none" }, { model: "m-base", effort: "" }, { model: "m-coder", effort: "" }])
  expect(offer()).not.toBeNull()                                                  // the new one is still all that is new
  await drag(within(list).getByText("coder"), 240, 20); await drop(20)
  expect(chips()).toEqual(["coderUsual", "baseNo thinking", "baseUsual"])
  fireEvent.click(within(list).getAllByRole("button", { name: "Take out base" }).find((b) => b.closest("li")!.textContent!.includes("No thinking"))!)
  expect([chips(), offer()]).toEqual([["coderUsual", "baseUsual"], null])
  press("Run as new")
  await holds(() => expect(c.get().run!.id).not.toBe(id))
  expect(s.get(c.get().run!.id)!.columns.map((x) => x.model)).toEqual(["m-coder", "m-base"])
})
