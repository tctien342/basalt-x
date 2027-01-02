// One alias more for a comparison that is there, the three ways to go on from one, and what hidden names still hide then.
import { afterEach, beforeEach, expect, mock, test } from "bun:test"
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { MemoryRouter, Route, Routes } from "react-router"

import { EngineProvider } from "@/app/engine"
import { TooltipProvider } from "@/components/ui/tooltip"
import { isOver, sideAt } from "../domain"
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
const { default: ComparePage } = await import("../index")

beforeEach(() => localStorage.clear())
afterEach(cleanup)
const tick = (ms = 0) => act(async () => { await settle(ms) })
const holds = (check: () => void) => waitFor(check, { timeout: 4000 })
const shows = (...said: string[]) => holds(() => { for (const t of said) expect(document.body.textContent).toContain(t) })
const press = (name: string | RegExp, at = 0) => fireEvent.click(screen.getAllByRole("button", { name })[at])
const names = () => screen.getAllByRole("region").map((r) => r.getAttribute("aria-label"))
type Spec = Parameters<ReturnType<typeof server>["add"]>[0]
/** A comparison on the page; `over`: every alias has answered. */
async function open({ over = true, models = ["m-base", "m-coder"], s = server(), ...spec }: Partial<Spec> & { over?: boolean; models?: string[]; s?: ReturnType<typeof server> } = {}) {
  const c = now = real.createCompare({ client: s.client, again: 5 }), id = s.add({ prompt: "Why?", kind: "text", aliases: models.map((model) => ({ model })), ...spec })
  await c.open()
  const end = (n: number) => { s.say(id, n, `words ${n}`); s.end(id, n, { thinking: 5, answer: 10 + n }) }
  if (over) s.get(id)!.answers.forEach((a) => end(a.n))
  render(<MemoryRouter initialEntries={[`/compare/${id}`]}><TooltipProvider><EngineProvider><Routes><Route path="/compare/:id?" element={<ComparePage />} /></Routes></EngineProvider></TooltipProvider></MemoryRouter>)
  await holds(() => expect(names().length).toBe(models.length * (spec.repeats ?? 1)))
  return { s, c, id, end }
}
const choose = async (alias: string) => { press("Add alias"); await tick(); press(new RegExp(`^${alias}`)) }

test("over: chosen with its level, its column comes by itself, the others are not touched, and it is in the history and in Run again", async () => {
  const { s, c, id, end } = await open({ temperature: 0 }), before = c.get().run!.sides
  await c.rows()
  await choose("writer")
  fireEvent.click(screen.getByRole("radio", { name: /^No thinking/ }))
  press("Add it")
  await holds(() => expect(names()).toEqual(["base", "coder", "writer, No thinking"]))
  expect(s.calls.at(-1)).toEqual({ method: "POST", path: `/v1/comparisons/${id}/aliases`, body: { model: "m-writer", effort: "none" } })
  await shows("2 of 3 done")
  expect(screen.queryByRole("button", { name: "Add it" })).toBeNull()
  expect(c.get().run!.sides.slice(0, 2).map((x) => [x.text, x.go, x.state])).toEqual(before.map((x) => [x.text, 0, "done"]))
  end(2)
  await shows("All done", "words 2")
  await c.rows()
  expect(c.get().rows![0]).toMatchObject({ counts: { all: 3, done: 3 }, columns: [{ model: "m-base" }, { model: "m-coder" }, { model: "m-writer", effort: "none" }] })
  press("Run again")
  await tick(5)
  expect(s.calls.at(-1)!.body).toMatchObject({ temperature: 0, aliases: [{ model: "m-base" }, { model: "m-coder" }, { model: "m-writer", effort: "none" }] })
})
test("while it runs, seen by a second page too, with each answer in its place when there are several", async () => {
  const { s, c, id, end } = await open({ over: false, repeats: 2 }), other = real.createCompare({ client: s.client, again: 5 }), off = other.watch(id)
  end(0); end(3)
  await tick(300)
  await choose("agent")
  press("Add it, 2 answers")
  await holds(() => expect(c.get().run!.sides.length).toBe(6))
  end(4); end(5)
  await holds(() => { for (const run of [c.get().run!, other.get().run!]) expect([0, 1].map((r) => [0, 1, 2].map((p) => run.sides[sideAt(run, p, r)].text))).toEqual([["words 0", "", "words 4"], ["", "words 3", "words 5"]]) })
  expect(c.get().run!.sides.map((x) => x.go)).toEqual(Array(6).fill(0))
  off()
})
test("six are the most, and it says so; what the server says against one is said where it was chosen", async () => {
  const { s, c } = await open({ models: ["m-base", "m-coder", "m-writer", "m-agent", "m-uncen"] })
  await choose("teacher")
  s.drop("m-teacher")
  press("Add it")
  await holds(() => expect(screen.getByRole("alert").textContent).toContain("m-teacher: this server has no such alias"))
  press("Another"); await tick(); press(/^coder ?, once more/)
  press("Add it")
  await holds(() => expect([names().length, !!screen.queryByRole("button", { name: "Add it" })]).toEqual([6, false]))
  press("Add alias")
  await shows("6 aliases are the most one comparison takes")
  expect(document.body.textContent).not.toContain("It gets the same prompt")
  expect(c.get().run!.columns.length).toBe(6)
})
test("an older server: it says that it cannot", async () => {
  const { s, c } = await open(), handle = s.client.comparisons.extend
  s.client.comparisons.extend = async (id) => handle(`${id}x`, { model: "m-writer" })
  await choose("writer")
  press("Add it")
  await shows("This server cannot do that yet. A newer one can.")
  expect(c.get().run!.columns.length).toBe(2)
})
test("hidden names: the columns are mixed when it comes and once more when it is done, and nothing says who is in it", async () => {
  const { c, end } = await open({ models: ["m-base", "m-coder", "m-writer"] })
  press("Hide names")
  const before = c.get().run!.order
  press("Add alias"); await tick()
  expect(document.body.textContent).not.toContain("once more")
  press(/^agent/)
  await shows("none of them shows who it is")
  press("Add it")
  await holds(() => expect(names()).toEqual(["Alias A", "Alias B", "Alias C", "Alias D"]))
  const during = c.get().run!.order
  expect([...during].sort()).toEqual([0, 1, 2, 3])
  expect(during).not.toEqual([...before, 3])
  end(3)
  await holds(() => expect(c.get().run!.sides.every((x) => isOver(x.state))).toBe(true))
  const after = c.get().run!.order
  expect(after).not.toEqual(during)
  await tick(300)
  expect(c.get().run!.order).toEqual(after)                                       // and then no more
  press("Show names")
  expect(names()).toEqual(after.map((at) => ["base", "coder", "writer", "agent"][at]))
  // names that were hidden once leave the columns as they lay: one that comes now goes behind them
  await c.extend([{ model: "m-uncen", effort: "" }])
  await holds(() => expect(c.get().run!.order).toEqual([...after, 4]))
  expect(JSON.parse(localStorage.getItem("basalt.compare.views")!)[c.get().run!.id].order).toEqual([...after, 4])
})
test("Edit as new says what it makes, and can be left; with only more aliases it offers to add them here", async () => {
  const { s, c, id } = await open(), posts = s.calls.length
  press("Edit as new")
  await shows("This makes a new comparison. The one you came from stays.")
  const offer = () => screen.queryByRole("button", { name: /^Only add/ })
  expect([offer(), !!screen.getByRole("button", { name: "Run as new" })]).toEqual([null, true])
  press("Cancel")
  expect(screen.queryByText(/This makes a new comparison/)).toBeNull()
  press(/^Edit as new: Why/)                                                      // the line with the prompt is the same way
  act(() => { c.add("m-writer"); c.add("m-agent") })
  expect(offer()!.textContent).toContain("Only add the 2 new aliases to that one")
  for (const change of [() => c.write("Why not?"), () => c.choose({ times: 2 }), () => c.pick(0, { effort: "none" })]) {
    act(change)
    expect(offer()).toBeNull()
    act(() => { c.write("Why?"); c.choose({ times: 1 }); c.pick(0, { effort: "" }) })
  }
  fireEvent.click(offer()!)
  await holds(() => expect(names()).toEqual(["base", "coder", "writer", "agent"]))
  expect(s.calls.slice(posts).map((x) => x.path)).toEqual(Array(2).fill(`/v1/comparisons/${id}/aliases`))
  await holds(() => expect(screen.queryByText(/This makes a new comparison/)).toBeNull())
  press("Stop all")
  await shows("Run again")
  press("Edit as new")
  press("Run as new")
  await holds(() => expect(c.get().run!.id).not.toBe(id))
  expect(s.get(id)!.columns.length).toBe(4)
})
test("one of another model: each column says by what it was written; alike, none does", async () => {
  const { s, c, end } = await open({ order: "measured" })
  expect(document.body.textContent).not.toContain("Written by")
  s.serve("agnes-3.1-pro")
  await choose("writer")
  await shows("Its speed is measured")
  press("Add it")
  await holds(() => expect(names().length).toBe(3))
  for (const [name, by] of [["base", "flash-next"], ["writer", "agnes-3.1-pro"]]) within(screen.getByRole("region", { name })).getByText(`Written by ${by}`)
  end(2)
  await holds(() => expect(c.get().run!.measured!.mixed).toBe(true))
  press("Hide names")
  expect(document.body.textContent).not.toContain("Written by")
})
test("a comparison of an older server, without models and packs, is read as before", async () => {
  const { c } = await open()
  const { columns, model, pack, waitsFor } = c.get().run!
  expect([columns.map((x) => x.base), model, pack, waitsFor]).toEqual([[undefined, undefined], "flash-next", undefined, undefined])
  press("Queue and history")
  await shows("All comparisons")
})
