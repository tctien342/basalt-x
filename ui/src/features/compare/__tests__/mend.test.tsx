// Files of answers, and one try more asked for by hand.
import { afterEach, beforeEach, expect, mock, test } from "bun:test"
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { MemoryRouter, Route, Routes } from "react-router"

import { EngineProvider } from "@/app/engine"
import { TooltipProvider } from "@/components/ui/tooltip"
import { fileOf, reportOf, SAID_MAX, type Side } from "../domain"
import { trouble } from "../pictures"
import type { Compare } from "../store"
import type { Check } from "../wire"
import { server, settle } from "./server"

Object.assign(globalThis, { ResizeObserver: class { observe() {} unobserve() {} disconnect() {} }, IntersectionObserver: class { observe() {} unobserve() {} disconnect() {} } })
const real = await import("../store"), files: { name: string; text: string; type: string }[] = []
let now = real.createCompare({ client: server().client })
const { useSyncExternalStore } = await import("react")
mock.module("../store", () => ({
  ...real, compare: new Proxy({}, { get: (_, k) => now[k as keyof typeof now] }),
  useCompare: <T,>(read: (s: Compare) => T) => useSyncExternalStore(now.subscribe, () => read(now.get())),
}))
const copies = await import("@/features/chat/copy")
mock.module("@/features/chat/copy", () => ({ ...copies, download: (name: string, text: string, type: string) => files.push({ name, text, type }) }))
const { default: ComparePage } = await import("../index")

beforeEach(() => { localStorage.clear(); files.length = 0 })
afterEach(cleanup)
const holds = (check: () => void) => waitFor(check, { timeout: 4000 }), shows = (...said: string[]) => holds(() => { for (const t of said) expect(document.body.textContent).toContain(t) })
const page = (x: string) => `<!doctype html><html><body>${x}</body></html>`, fenced = (x: string) => "```html\n" + x + "\n```"
async function open(kind: "html" | "text" = "html", retries = 2) {
  const s = server(), c = now = real.createCompare({ client: s.client, again: 5 })
  await c.open()
  c.choose({ kind, retries, picks: ["m-base", "m-coder"].map((model) => ({ model, effort: "" })) })
  c.write("Trà sữa: a page")
  await c.start()
  const id = c.get().run!.id
  render(<MemoryRouter initialEntries={[`/compare/${id}`]}><TooltipProvider><EngineProvider><Routes><Route path="/compare/:id?" element={<ComparePage />} /></Routes></EngineProvider></TooltipProvider></MemoryRouter>)
  await act(async () => { await settle(5) })
  return { s, c, id }
}
const at = (name: string) => within(screen.getByRole("region", { name })), press = (name: string, of: string) => fireEvent.click(at(name).getByRole("button", { name: of }))

const side = (more: Partial<Side>): Side => ({ n: 0, state: "done", text: "", thinking: "", figures: {}, own: {}, check: null, earlier: [], speed: null, go: 0, by: null, patch: "", places: null, leftOut: null, ...more })
test("an answer as a file: named by title and alias, whole, also when a retry wrote changes, was stopped or gave no page", () => {
  const svg = "<svg viewBox='0 0 1 1'><path d='M0 0'/></svg>"
  expect(fileOf(side({ text: `So:\n${fenced(page("a"))}\nEnjoy.` }), "html", "Trang giới thiệu: Đà Lạt", "flash coder/2", 0)).toEqual({ name: "trang-gioi-thieu-da-lat-flash-coder-2.html", text: page("a"), type: "text/html" })
  expect(fileOf(side({ text: svg }), "svg", "A cat", "B", 1)).toEqual({ name: "a-cat-b-2.svg", text: svg.replace("<svg", '<svg xmlns="http://www.w3.org/2000/svg"'), type: "image/svg+xml" })
  expect(fileOf(side({ text: "# Hi" }), "text", "?", "A", 0)).toEqual({ name: "comparison-a.md", text: "# Hi", type: "text/markdown" })
  expect(fileOf(side({ text: "I cannot." }), "html", "x", "a", 0)?.name).toBe("x-a.md")
  expect(fileOf(side({ state: "stopped", patch: "<<<<<<< SEARCH", earlier: [side({ text: fenced(page("whole")) }) as never] }), "html", "x", "a", 0)?.text).toBe(page("whole"))
  expect(fileOf(side({ state: "stopped", text: "```html\n<!doctype html><p>cut of" }), "html", "x", "a", 0)?.text).toBe("<!doctype html><p>cut of")
  expect(fileOf(side({ state: "failed" }), "html", "x", "a", 0)).toBeNull()
})
test("what is told: the check's faults, and an error seen here with the code round it, once", () => {
  const code = Array.from({ length: 20 }, (_, i) => `line${i + 1}()`).join("\n"), check = (errors: object[]): Check => ({ sound: !errors.length, browser: true, gaps: [], errors: errors as never, notes: [] })
  expect(reportOf(check([]), undefined, code)).toBe("")
  expect(reportOf(check([{ kind: "script", text: "Uncaught TypeError: x is null", line: 4, source: "line4()" }, { kind: "empty", text: "Empty", line: null, source: null, stack: [["f", 3], ["draw", 7], ["", 9]] }]), { text: "Uncaught TypeError: x is null (line 4)", lines: [4] }, code)).toBe("Uncaught TypeError: x is null (line 4: line4())\n\nEmpty\ncalled from draw, line 7\ncalled from line 9")
  expect(reportOf(null, { text: "Uncaught Error: no (line 3)", lines: [3, 12, 99] }, code)).toBe("When it runs in a browser: Uncaught Error: no (line 3)\n  1 | line1()\n  2 | line2()\n> 3 | line3()\n  4 | line4()\n  5 | line5()\ncalled from line 12: line12()")
  expect(reportOf(null, { text: "Script error.", lines: [] }, code)).toBe("When it runs in a browser: Script error.")
  expect(reportOf(null, { text: "e".repeat(9000), lines: [1] }, "x".repeat(9000)).length).toBeLessThan(SAID_MAX)
})
test("the file of the answer that is looked at, under its alias; with hidden names under its letter", async () => {
  const { s, c, id } = await open()
  expect((at("base").getByRole("button", { name: "Download" }) as HTMLButtonElement).disabled).toBe(true)
  s.say(id, 0, fenced(page("one"))); s.end(id, 0); s.check(id, 0, [{ text: "x is null" }])
  s.patch(id, 0, "<<<<<<< SEARCH\none"); s.patched(id, 0, fenced(page("two")), 1); s.end(id, 0); s.check(id, 0)
  await shows("Sound after 1 retry")
  press("base", "Download")
  fireEvent.click(at("base").getByRole("button", { name: "1" }))
  press("base", "Download")
  expect(files).toEqual([{ name: "tra-sua-a-page-base.html", text: page("two"), type: "text/html" }, { name: "tra-sua-a-page-base.html", text: page("one"), type: "text/html" }])
  act(() => c.hide(true))
  const mine = String.fromCharCode(65 + c.get().run!.order.indexOf(0))
  press(`Alias ${mine}`, "Download"); press(`Alias ${mine}`, "Open large")
  fireEvent.click(within(screen.getByRole("dialog")).getByRole("button", { name: "Download" }))
  expect(files.slice(2).map((f) => f.name)).toEqual(Array(2).fill(`tra-sua-a-page-${mine.toLowerCase()}.html`))
})
test("mended by hand: what is found is shown first, the reader's words go out, each press is one retry more and the tries before stay", async () => {
  const { s, id } = await open("html", 0), code = page("\n<script>\nboom()\n</script>")
  s.say(id, 0, fenced(code))
  await shows("Writes")
  expect(at("base").queryByRole("button", { name: "Mend" })).toBeNull()               // not while it writes
  s.end(id, 0); s.check(id, 0)
  await shows("Sound at once")
  press("base", "Mend")
  const words = () => screen.getByLabelText("What is wrong") as HTMLTextAreaElement, go = () => screen.getByRole("button", { name: "Mend it" }) as HTMLButtonElement
  expect([words().value, go().disabled]).toEqual(["", true])
  press("base", "Mend")
  act(() => trouble.note(code, "Uncaught ReferenceError: boom is not defined (line 3)", [3]))
  press("base", "Mend")
  expect(words().value).toContain("> 3 | boom()")
  fireEvent.change(words(), { target: { value: `${words().value}\nAnd it is too dark.` } })
  screen.getByText("It is retry 1")
  fireEvent.click(go())
  await shows("Mending, 1 of 1", "Mended by hand")
  expect(s.calls.at(-1)).toEqual({ method: "POST", path: `/v1/comparisons/${id}/answers/0/mend`, body: { said: "When it runs in a browser: Uncaught ReferenceError: boom is not defined (line 3)\n  1 | <!doctype html><html><body>\n  2 | <script>\n> 3 | boom()\n  4 | </script></body></html>\nAnd it is too dark." } })
  s.patched(id, 0, fenced(page("better")), 1); s.end(id, 0); s.check(id, 0, [{ text: "y is null", line: 2, source: "y.z" }])
  await shows("Failed after 1 retry")
  press("base", "What was said")
  await shows("And it is too dark.")
  press("base", "Mend")
  expect(words().value).toBe("y is null (line 2: y.z)")
  fireEvent.click(go())
  await shows("Mending, 2 of 2")
  s.say(id, 0, fenced(page("good"))); s.end(id, 0); s.check(id, 0)
  await shows("Sound after 2 retries")
  expect(within(at("base").getByRole("group", { name: "Tries" })).getAllByRole("button").length).toBe(3)
  fireEvent.click(at("base").getByRole("button", { name: "1" }))
  expect(at("base").queryByRole("button", { name: "Mend" })).toBeNull()               // it goes on from the newest one
})
test("an alias that is not served says so and nothing changes; with hidden names not who; one that was stopped can be mended; a text cannot", async () => {
  const { s, c, id } = await open()
  s.say(id, 0, fenced(page("half"))); s.say(id, 1, fenced(page("x")))
  await shows("Writes")
  await act(async () => { await c.stop(0, 0) })
  await shows("Stopped")
  s.drop("m-base")
  const attempt = async (who: string) => { press(who, "Mend"); fireEvent.change(screen.getByLabelText("What is wrong"), { target: { value: "It is empty." } }); fireEvent.click(screen.getByRole("button", { name: "Mend it" })) }
  await attempt("base")
  await shows("m-base: this server has no such alias")
  expect([s.get(id)!.answers[0].state, s.get(id)!.answers[0].try, (screen.getByLabelText("What is wrong") as HTMLTextAreaElement).value]).toEqual(["stopped", 1, "It is empty."])
  press("base", "Mend")
  act(() => c.hide(true))
  await attempt(`Alias ${String.fromCharCode(65 + c.get().run!.order.indexOf(0))}`)
  await shows("It cannot be asked now. Why is said with the names.")
  expect(document.body.textContent).not.toContain("m-base")
  cleanup()
  const t = await open("text")
  t.s.say(t.id, 0, "Hi"); t.s.end(t.id, 0)
  await shows("Done")
  expect(screen.queryByRole("button", { name: "Mend" })).toBeNull()
})
