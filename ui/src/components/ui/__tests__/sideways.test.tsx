import { cleanup, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, beforeEach, expect, it } from "bun:test"
import { act } from "react"

import { Segmented } from "../segmented"
import { Sideways } from "../sideways"

/** Nothing is laid out here: every thing in the row is 100 px wide and the box 250. */
let box = 250, seen: { f: () => void; of: Element[] }[] = [], drawn = 0
const old = { RO: globalThis.ResizeObserver, by: Element.prototype.scrollBy }, props = ["clientWidth", "scrollWidth", "offsetWidth", "offsetLeft"] as const, was = props.map((p) => Object.getOwnPropertyDescriptor(HTMLElement.prototype, p) ?? Object.getOwnPropertyDescriptor(Element.prototype, p))
const things = (el: Element) => el.querySelectorAll("[data-row] > button").length
beforeEach(() => {
  box = 250; seen = []; drawn = 0
  const width: Record<(typeof props)[number], (this: HTMLElement) => number> = { clientWidth() { return box }, scrollWidth() { return Math.max(box, things(this) * 100) }, offsetWidth() { return 100 }, offsetLeft() { const row = this.closest("[data-row]"); return row ? [...row.children].indexOf(this) * 100 : 0 } }
  for (const p of props) Object.defineProperty(HTMLElement.prototype, p, { configurable: true, get: width[p] })
  globalThis.ResizeObserver = class { of: Element[] = []; constructor(f: () => void) { seen.push({ f, of: this.of }) } observe(e: Element) { this.of.push(e) } disconnect() {} unobserve() {} } as never
  Element.prototype.scrollBy = function (this: Element, to: ScrollToOptions) { this.scrollLeft += to.left!; fireEvent.scroll(this) } as never
})
afterEach(() => {
  cleanup(); globalThis.ResizeObserver = old.RO; Element.prototype.scrollBy = old.by
  props.forEach((p, i) => { Reflect.deleteProperty(HTMLElement.prototype, p); if (was[i] && !(p in HTMLElement.prototype)) Object.defineProperty(HTMLElement.prototype, p, was[i]!) })
})
function Told() { drawn++; return null }
const line = (n: number, at = "") => <Sideways data-row="" role="group" aria-label="Things" at={at}>{Array.from({ length: n }, (_, i) => <button key={i} type="button" aria-pressed={String(i) === at}>{i}</button>)}<Told /></Sideways>
const view = () => screen.getByRole("group").parentElement!, edges = () => [view().hasAttribute("data-left"), view().hasAttribute("data-right")], arrows = () => [...view().parentElement!.querySelectorAll<HTMLElement>(":scope > button")]
const scroll = (to: number) => { view().scrollLeft = to; fireEvent.scroll(view()) }

it("fades and has an arrow only at a side where there is more, and none when all fits", () => {
  const { rerender } = render(line(2))
  expect([edges(), arrows().length]).toEqual([[false, false], 0])
  rerender(line(5)); act(() => seen[0].f())           // what is in it grew: it is watched too, not only the box
  expect(seen[0].of).toEqual([view(), screen.getByRole("group")])
  expect([edges(), arrows().length]).toEqual([[false, true], 1])
  scroll(120); expect([edges(), arrows().length]).toEqual([[true, true], 2])
  scroll(250); expect([edges(), arrows().length]).toEqual([[true, false], 1])
  box = 600; view().scrollLeft = 0; act(() => seen[0].f())      // a browser puts it back itself
  expect(arrows().length).toBe(0)
})

it("draws nothing anew while it scrolls and both sides stay as they are", () => {
  render(line(9)); scroll(100)
  const before = drawn, html = view().parentElement!.innerHTML
  for (let x = 101; x < 160; x++) scroll(x)
  expect(drawn).toBe(before); expect(view().parentElement!.innerHTML).toBe(html)
})

it("goes on by an arrow, which is no stop for Tab, and unknown to a screen reader", () => {
  render(line(9))
  fireEvent.click(arrows()[0])
  expect(view().scrollLeft).toBe(162)
  expect(arrows().map((a) => [a.tabIndex, a.getAttribute("aria-hidden")])).toEqual([[-1, "true"], [-1, "true"]])
  expect(screen.getAllByRole("button").length).toBe(9)
})

it("is moved by a finger that sets out from an arrow, and not by a mouse", () => {
  render(line(9))
  const drag = (pointerType: string) => { const a = arrows()[0]; fireEvent.pointerDown(a, { pointerType, clientX: 240 }); fireEvent.pointerMove(a, { pointerType, clientX: 100 }); return view().scrollLeft }
  expect(drag("mouse")).toBe(0); expect(drag("touch")).toBe(140)
})

it("brings the chosen one into sight when it changes, and leaves a place that the reader scrolled to", () => {
  const { rerender } = render(line(9, "8"))
  expect(view().scrollLeft).toBeGreaterThanOrEqual(650)
  scroll(0); act(() => seen[0].f())
  expect(view().scrollLeft).toBe(0)
  rerender(line(9, "4"))
  expect(view().scrollLeft).toBeGreaterThanOrEqual(250); expect(view().scrollLeft).toBeLessThanOrEqual(400)
})

it("has what the keyboard goes to whole in sight, and does not move under a mouse that presses", () => {
  render(line(9)); const to = screen.getAllByRole("button")[5], by = to.matches.bind(to)
  let keys = false; to.matches = ((s: string) => (s === ":focus-visible" ? keys : by(s))) as typeof to.matches
  fireEvent.focus(to); expect(view().scrollLeft).toBe(0)
  keys = true; fireEvent.focus(to); expect(view().scrollLeft).toBe(394)
})

it("is what a choice of a few stands in", () => {
  render(<Segmented label="Days" value="c" onChange={() => {}} options={["a", "b", "c", "d"].map((v) => ({ value: v, label: v }))} />)
  expect(screen.getByRole("group", { name: "Days" }).parentElement!.className).toContain("sideways")
  expect(screen.getAllByRole("button").length).toBe(4)
})
