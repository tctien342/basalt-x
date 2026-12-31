import { afterEach, beforeEach, expect, test } from "bun:test"
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react"

import { Confirm } from "@/components/ui/overlay"
import { TooltipProvider } from "@/components/ui/tooltip"
import { Rows } from ".."
import { watchSoft } from "../soft"

const old = Element.prototype.animate
let calls: { el: Element; frames: unknown }[] = [], done: (() => void)[] = [], stop = () => {}
beforeEach(() => {
  calls = []; done = []
  Element.prototype.animate = function (this: Element, frames: unknown) { calls.push({ el: this, frames }); return { finished: new Promise<void>((r) => done.push(r)), cancel() {} } as unknown as Animation }
  Element.prototype.getAnimations ??= () => []
  // nothing is laid out here: what is asked for its size has some
  Object.defineProperty(HTMLElement.prototype, "offsetHeight", { configurable: true, get: () => 20 })
  stop = watchSoft()
})
afterEach(() => { cleanup(); stop(); Element.prototype.animate = old; delete (HTMLElement.prototype as { offsetHeight?: unknown }).offsetHeight; document.querySelectorAll("[data-ghost]").forEach((g) => g.remove()) })
const settle = () => act(async () => { await new Promise((r) => setTimeout(r, 0)) })
const page = (line: boolean, more?: React.ReactNode) => <main id="main"><div>{line ? <p>Not saved</p> : null}<b>below</b>{more}</div></main>

test("what comes with its page does not move, what comes later makes room for itself", async () => {
  const { rerender } = render(page(true))
  await settle()
  expect(calls).toEqual([])
  rerender(page(false)); await settle(); rerender(page(true)); await settle()
  const last = calls.at(-1)!
  expect(last.el.textContent).toBe("Not saved")
  expect(JSON.stringify(last.frames)).toContain('"height":"0px"')
})
test("what goes is gone at once; a copy that nobody can reach closes in its place", async () => {
  const { container, rerender } = render(page(true))
  rerender(page(false)); await settle()
  const ghost = container.querySelector<HTMLElement>("[data-ghost]")!
  expect(ghost.nextElementSibling!.textContent).toBe("below"); expect(ghost.inert).toBe(true); expect(ghost.getAttribute("aria-hidden")).toBe("true")
  done.forEach((f) => f()); await settle()
  expect(container.textContent).toBe("below")
})
test("a box that changes again and again holds still, and so does what is asked to", async () => {
  const { rerender } = render(page(false))
  for (let i = 0; i < 8; i++) { rerender(page(i % 2 === 0)); await act(async () => { await new Promise((r) => setTimeout(r, 60)) }) }
  expect(calls.length).toBe(4)
  calls = []
  const quiet = (on: boolean) => <main id="main"><div data-still>{on ? <p>x</p> : null}</div><Rows>{on ? [<li key="a">a</li>] : []}</Rows></main>
  rerender(quiet(false)); await settle(); calls = []
  rerender(quiet(true)); await settle()
  expect(calls.filter((c) => c.el.tagName === "P")).toEqual([])
  expect(calls.filter((c) => c.el.tagName === "LI").length).toBe(1)   // by `Rows` alone
})
test("a dialog that is no longer drawn leaves a fading copy, and the focus is back at once", async () => {
  const at = (open: boolean) => <TooltipProvider><main id="main"><button>Delete</button>{open ? <Confirm open onOpenChange={() => {}} title="Delete it?" description="For good." action="Delete it" onConfirm={() => {}} /> : null}</main></TooltipProvider>
  const { rerender } = render(at(false)), opener = screen.getByText("Delete")
  opener.focus()
  rerender(at(true)); await settle()
  expect(document.activeElement!.closest("[role=dialog]")).not.toBeNull()
  document.querySelectorAll<HTMLElement>("[data-comes]").forEach((e) => { e.style.opacity = "0.4" })   // on its way in
  rerender(at(false)); await settle()
  const ghost = document.querySelector<HTMLElement>("[data-ghost][data-comes=dialog]")!
  expect(ghost.inert).toBe(true); expect(ghost.getAttribute("aria-hidden")).toBe("true")
  expect(ghost.outerHTML).not.toMatch(/ (role|id)=/)     // nothing that looks for the dialog finds its copy
  expect(document.querySelector("[role=dialog]")).toBeNull()
  expect(ghost.style.getPropertyValue("--from-o")).toBe("0.4")
  expect(document.activeElement).toBe(opener)
  fireEvent(ghost, new Event("animationend"))
  expect(document.querySelector("[data-ghost][data-comes=dialog]")).toBeNull()
})
