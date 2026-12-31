import { afterEach, beforeEach, expect, mock, test } from "bun:test"
import { act, cleanup, fireEvent, render, screen, within } from "@testing-library/react"
import { MemoryRouter } from "react-router"

import { EngineProvider } from "@/app/engine"
import { TooltipProvider } from "@/components/ui/tooltip"
import type { Compare } from "../store"
import { memory, server, settle } from "./server"

Object.assign(globalThis, { ResizeObserver: class { observe() {} disconnect() {} }, IntersectionObserver: class { observe() {} disconnect() {} } })
const real = await import("../store")
let now = real.createCompare({ client: server().client, kept: memory() })
const { useSyncExternalStore } = await import("react")
mock.module("../store", () => ({
  ...real, compare: new Proxy({}, { get: (_, k) => now[k as keyof typeof now] }),
  useCompare: <T,>(read: (s: Compare) => T) => useSyncExternalStore(now.subscribe, () => read(now.get())),
}))
const { default: ComparePage } = await import("../index")

beforeEach(() => localStorage.clear())
afterEach(cleanup)
const tick = (ms = 0) => act(async () => { await settle(ms) })
async function open(kind: "text" | "html" | "svg" = "text", names = ["m-base", "m-coder", "m-writer"], times = 1) {
  const s = server(), c = now = real.createCompare({ client: s.client, kept: memory(), chatting: () => false })
  await c.open()
  c.choose({ kind, times, picks: names.map((model) => ({ model, effort: "" })) })
  const view = render(<MemoryRouter><TooltipProvider><EngineProvider><ComparePage /></EngineProvider></TooltipProvider></MemoryRouter>)
  await tick()
  return { s, c, view }
}
const ask = async (text = "Why?") => { fireEvent.change(screen.getByLabelText("Prompt"), { target: { value: text } }); fireEvent.click(screen.getByRole("button", { name: "Run" })); await tick() }

test("from an empty page to answers beside each other", async () => {
  const { s } = await open()
  expect((screen.getByRole("button", { name: "Run" }) as HTMLButtonElement).disabled).toBe(true)
  fireEvent.click(screen.getByText("A riddle with a catch"))
  expect((screen.getByLabelText("Prompt") as HTMLTextAreaElement).value).toContain("Three switches")
  await ask()
  const one = screen.getByRole("region", { name: "base" })
  within(one).getByText("Waits for a free place in the engine.")
  s.of("m-base").say("**Because** of air.")
  await tick(120)
  within(one).getByText("Because")
  within(one).getByText("Writes")
  s.of("m-coder").send({ error: { message: "Out of room." } })
  s.of("m-base").end()
  await tick(120)
  within(one).getByText("50.0 tok/s")
  within(screen.getByRole("region", { name: "coder" })).getByText("Out of room.")
  screen.getByText("2 of 3 done")
  expect(screen.queryByRole("button", { name: "Share your comparison" })).toBeNull()        // only a whole run is a picture
  s.of("m-writer").say("x"); s.of("m-writer").end()
  await tick(120)
  screen.getByRole("button", { name: "Share your comparison" })
})
test("hidden names: neither a name, an avatar, a figure, the thinking nor a reason stands on the columns", async () => {
  const { s, c, view } = await open("html")
  await ask()
  fireEvent.click(screen.getByRole("button", { name: "Hide names" }))
  s.of("m-base").think("I am m-base."); s.of("m-base").say("<!doctype html><p>a</p></html>")
  s.of("m-coder").send({ error: { message: "m-coder is out of room." } })
  await tick(120)
  s.of("m-base").end()
  await tick(120)
  const html = view.container.innerHTML.replace(/class="[^"]*"/g, "")
  expect(html).not.toMatch(/\bbase\b|coder|writer|tok\/s|tokens|data-look|Thinks|Thought|out of room/)
  expect(screen.getAllByRole("region").map((r) => r.getAttribute("aria-label"))).toEqual(["Alias A", "Alias B", "Alias C"])
  const at = c.get().runs[0].order.indexOf(0)
  fireEvent.click(screen.getByRole("button", { name: "Show names" }))
  expect(screen.getAllByRole("region")[at].getAttribute("aria-label")).toBe("base")
  within(screen.getAllByRole("region")[at]).getByText("50.0 tok/s")
  c.stop()
})
test("a run goes on while another page is open", async () => {
  const { s, view } = await open()
  await ask("Go on")
  view.unmount()
  s.of("m-writer").say("While away.")
  s.of("m-writer").end()
  await settle(100)
  render(<MemoryRouter><TooltipProvider><EngineProvider><ComparePage /></EngineProvider></TooltipProvider></MemoryRouter>)
  await tick()
  within(screen.getByRole("region", { name: "writer" })).getByText("While away.")
  now.stop()
})
test("a reply without a page says so and shows its words; the code is one press away from a page", async () => {
  const { s } = await open("html", ["m-base", "m-coder"])
  await ask("A page")
  s.of("m-base").say("I cannot do that."); s.of("m-base").end()
  s.of("m-coder").say("```html\n<!doctype html>\n<p>Hi</p>\n</html>\n```"); s.of("m-coder").end()
  await tick(150)
  within(screen.getByRole("region", { name: "base" })).getByText(/No HTML in this reply/)
  const two = screen.getByRole("region", { name: "coder" })
  expect(two.querySelector("iframe")?.getAttribute("sandbox") ?? "allow-scripts allow-forms").toBe("allow-scripts allow-forms")
  fireEvent.click(screen.getByRole("button", { name: "Code" }))
  await tick(50)
  expect(two.querySelector("code")!.textContent).toBe("<!doctype html>\n<p>Hi</p>\n</html>")
})
test("the text that goes with a page is shown and can be changed and taken back", async () => {
  const { s, c } = await open("svg", ["m-base", "m-coder"])
  screen.getByText(/one self-contained SVG/)
  fireEvent.click(screen.getByRole("button", { name: "Change" }))
  fireEvent.change(screen.getByLabelText("Goes with the prompt"), { target: { value: "Only two colours." } })
  await ask("A cat")
  expect(s.lines[0].body.messages[0].content).toBe("A cat\n\nOnly two colours.")
  c.stop()
  await tick(10)
})
test("the last runs: open one again, delete one and take that back", async () => {
  const { s, c } = await open("text", ["m-base", "m-coder"])
  for (const q of ["First", "Second"]) {
    if (q === "Second") fireEvent.click(screen.getByRole("button", { name: "New" }))
    await ask(q)
    for (const l of s.lines.slice(-2)) { l.say(`${q} answer`); l.end() }
    await tick(100)
  }
  fireEvent.click(screen.getByRole("button", { name: /Last runs/ }))
  fireEvent.click(screen.getByText("First"))
  await tick(50)
  expect(screen.getAllByText("First answer").length).toBe(2)
  fireEvent.click(screen.getByRole("button", { name: /Last runs/ }))
  fireEvent.click(screen.getAllByRole("button", { name: "Delete run" })[0])
  expect(c.get().runs.map((r) => r.prompt)).toEqual(["First"])
})
test("repeats: a head with the mean and the range over each column, one letter for all its answers while names are hidden, and one round at a time", async () => {
  const { s, view } = await open("text", ["m-base", "m-coder"], 2)
  await ask()
  s.lines.forEach((l, i) => { l.say(`answer ${i}`); l.end({ timings: { predicted_per_second: 40 + i * 10 } }) })
  await tick(120)
  expect(view.container.textContent).toContain("Mean40 tokens50.0 tok/s (40.0 to 60.0)")
  expect(within(screen.getByRole("region", { name: "base, answer 2" })).getByText("answer 2")).toBeTruthy()
  fireEvent.click(screen.getByRole("button", { name: "Hide names" }))
  expect(screen.getAllByRole("region").map((r) => r.getAttribute("aria-label"))).toEqual(["Alias A, answer 1", "Alias B, answer 1", "Alias A, answer 2", "Alias B, answer 2"])
  expect(view.container.innerHTML.replace(/class="[^"]*"/g, "")).not.toMatch(/\bbase\b|coder|tok\/s|data-look/)
  fireEvent.click(screen.getByRole("group", { name: "Which answers" }).querySelectorAll("button")[1])
  expect(screen.getAllByRole("region").length).toBe(2)
  fireEvent.click(screen.getAllByRole("button", { name: "Open large" })[0])
  const large = () => within(screen.getByRole("dialog"))
  large().getByText("Answer 2 of 2")
  fireEvent.keyDown(screen.getByRole("dialog"), { key: "ArrowDown" })
  large().getByText("Answer 1 of 2")
  fireEvent.keyDown(screen.getByRole("dialog"), { key: "ArrowRight" })
  large().getByText("2 of 2")
})
