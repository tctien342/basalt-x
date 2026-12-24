/** The Tools page against a server made up from the contract: what is sent, what asks first, and that no text is lost. */
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { createMemoryRouter, RouterProvider } from "react-router"
import { afterEach, beforeEach, expect, test } from "bun:test"

import { EngineProvider } from "@/app/engine"
import { TooltipProvider } from "@/components/ui/tooltip"
import { world } from "../../../../dev/engine"
import { toolsServer } from "../../../../dev/tools-server"
import ToolsPage from "../index"
import { argsOf, draftOf, problems, type Tried } from "../domain"
import { driftOf, signatureOf } from "../signature"
import { STARTS } from "../starts"

const real = globalThis.fetch
/** What the assistant does, a call or its last words a round. */
let script: ([string, object] | string)[], hold = false, stopped = false, away = false
function says(body: any): Response {
  const next = script.shift() ?? "Done.", asked = body.messages.findLast((m: any) => m.role === "user").content
  questions.push(asked)
  const choice = typeof next === "string" ? { delta: { content: next }, finish_reason: "stop" } : { delta: { tool_calls: [{ index: 0, id: `c${questions.length}`, function: { name: next[0], arguments: JSON.stringify(next[1]) } }] }, finish_reason: "tool_calls" }
  return new Response(`data: ${JSON.stringify({ choices: [choice] })}\n\n`, { headers: { "Content-Type": "text/event-stream" } })
}
let questions: string[]
let asked: string[]
let server: ReturnType<typeof toolsServer>, sent: { method: string; path: string; body: any }[], attempt: Tried | undefined
beforeEach(() => {
  sent = []; asked = []; attempt = undefined; script = []; questions = []; hold = stopped = away = false; localStorage.clear()
  server = toolsServer(undefined, () => attempt ?? { ok: true, result: { close: 188.4 }, stdout: "asked\n", error: null, line: null, ms: 12 })
  globalThis.fetch = (async (path: string, init: RequestInit = {}) => {
    const method = init.method ?? "GET", body = init.body ? JSON.parse(String(init.body)) : {}
    if (method !== "GET") sent.push({ method, path, body })
    else asked.push(path)
    if (path === "/api/state/stream" && !away) return new Response(new ReadableStream({ start(c) { c.enqueue(new TextEncoder().encode(`data: ${JSON.stringify(world("idle", "run", 0).frame)}\n\n`)) } }), { headers: { "Content-Type": "text/event-stream" } })
    if (path === "/v1/chat/completions") return says(body)
    if (path === "/v1/lora/aliases") return new Response(JSON.stringify({ base: "m-base", aliases: ["m-base", "m-trader", "m-writer"].map((name) => ({ name, display: "", protected: name === "m-base" ? "base" : null, tools: server.aliases[name] })) }))
    if (path.startsWith("/v1/lora/aliases/")) { const name = path.split("/").pop()!; server.aliases[name] = body.tools; return new Response(JSON.stringify({ alias: { name, tools: body.tools } })) }
    if (path === "/v1/tools/try" && hold) await new Promise((_, no) => init.signal!.addEventListener("abort", () => { stopped = true; no(new DOMException("stopped", "AbortError")) }))
    const got = path.startsWith("/v1/tools") ? server.answer(method, path, body) : { status: 404, body: {} }
    return new Response(JSON.stringify(got.body), { status: got.status })
  }) as typeof fetch
})
afterEach(() => { cleanup(); globalThis.fetch = real })

function open(path: string) {
  const router = createMemoryRouter([{ path: "/tools/:name?", element: <ToolsPage /> }, { path: "*", element: <p>elsewhere</p> }], { initialEntries: [path] })
  render(<TooltipProvider><EngineProvider><RouterProvider router={router} /></EngineProvider></TooltipProvider>)
  return router
}
const button = (name: string | RegExp) => screen.getByRole("button", { name }) as HTMLButtonElement
const click = async (el: Element) => { await act(async () => { fireEvent.click(el) }) }
const type = (el: Element, value: string) => fireEvent.change(el, { target: { value } })
const description = () => screen.findByLabelText("Description") as Promise<HTMLTextAreaElement>
const tries = () => screen.getAllByRole("button", { name: "Try it" }).find((b) => (b as HTMLButtonElement).type === "submit")!

test("the list shows both kinds, says what leaves the network, and finds a tool by its text", async () => {
  open("/tools")
  await screen.findByText("Price history")
  expect(screen.getByText("Calculator")).toBeTruthy()
  expect(screen.getAllByText(/outside your network/)).toHaveLength(1)
  expect(screen.getByText(/Notes are off on this server/)).toBeTruthy()
  type(screen.getByLabelText("Search tools"), "share cost")
  await waitFor(() => expect(screen.queryByText("Calculator")).toBeNull())
  expect(screen.getByText("Price history")).toBeTruthy()
})

test("a switch is saved at once", async () => {
  open("/tools")
  await click(await screen.findByRole("switch", { name: "Calculator: on by default for aliases" }))
  expect(sent).toEqual([{ method: "PUT", path: "/v1/tools/internal_calculate", body: { enabled: true, default: false } }])
  await waitFor(() => expect(screen.getByRole("switch", { name: "Calculator: on by default for aliases" }).getAttribute("aria-checked")).toBe("false"))
})

test("a save that comes too late keeps the text, and is sent only when the user says so", async () => {
  open("/tools/internal_price")
  type(await description(), "Mine")
  server.answer("PUT", "/v1/tools/internal_price", { rev: 3, timeout_s: 40 })
  await click(button("Save tool"))
  await screen.findByText("Saved somewhere else in the meantime")
  expect((await description()).value).toBe("Mine")
  expect(button("Save tool").disabled).toBe(true)
  await click(button("Save mine as the next version"))
  await waitFor(() => expect(sent.map((s) => s.body.rev)).toEqual([3, 4]))
  expect(sent[1].body).toMatchObject({ description: "Mine", timeout_s: 15 })
  await waitFor(() => expect(screen.queryByText("Saved somewhere else in the meantime")).toBeNull())
})

test("a try sends what is in the editor, with typed arguments, and shows what came out", async () => {
  open("/tools/internal_price")
  await description()
  const form = within(document.getElementById("try")!)
  await click(tries())
  expect(sent).toEqual([])                                            // a required one is empty
  expect(form.getByText("Needed")).toBeTruthy()
  type(form.getByRole("textbox"), "NVDA"); type(form.getByRole("combobox"), "30")
  await click(tries())
  expect(sent[0]).toMatchObject({ method: "POST", path: "/v1/tools/try", body: { kind: "system", args: { symbol: "NVDA", days: 30 }, timeout_s: 15 } })
  await form.findByText(/188\.4/)
  attempt = { ok: false, result: null, stdout: "", error: "RuntimeError: no host", line: 7, ms: 3 }
  await click(tries())
  await form.findByText("Error in line 7")
  expect(form.getByText(/raise RuntimeError\(out\.err\)/)).toBeTruthy()
})

test("a new tool says what is missing and is sent without a rev", async () => {
  const router = open("/tools/new")
  await click(await screen.findByRole("button", { name: "Empty" }))
  await click(button("Create tool"))
  expect(sent).toEqual([])
  expect(screen.getByText("The model needs to know what the tool does and when to use it.")).toBeTruthy()
  type(screen.getByLabelText("Name"), "hello"); type(await description(), "Says hello.")
  await click(button("Create tool"))
  expect(sent[0]).toMatchObject({ method: "PUT", path: "/v1/tools/internal_hello", body: { kind: "sandbox", default: false } })
  expect(sent[0].body).not.toHaveProperty("rev")
  await waitFor(() => expect(router.state.location.pathname).toBe("/tools/internal_hello"))
  // the next step: who has it
  await screen.findByText("Saved. Who should have it?")
  expect((await screen.findByRole("switch", { name: "internal_hello for m-base" }) as HTMLButtonElement).disabled).toBe(true)          // a protected one goes by the default
  await click(screen.getByRole("switch", { name: "internal_hello for m-trader" }))
  expect(sent.at(-1)).toEqual({ method: "POST", path: "/v1/lora/aliases/m-trader", body: { tools: { internal_price: true, internal_regex: false, internal_hello: true } } })
  await waitFor(() => expect(screen.getByRole("switch", { name: "internal_hello for m-trader" }).getAttribute("aria-checked")).toBe("true"))
})

test("a wish becomes a draft in the editor, a failed try is repaired against it, and only the person saves", async () => {
  const code = "def run(text: str):\n    return text.uper()\n"
  script = [["tool_write", { name: "shout", description: "Makes a text loud.", kind: "sandbox", params: [{ name: "text", type: "string" }], code }], "It makes a text loud."]
  open("/tools/new")
  type(await screen.findByLabelText("What should it do?"), "Make a text loud")
  await click(button("Write it for me"))
  await screen.findByText("It makes a text loud.")
  expect(questions[0]).toContain("Make a text loud")
  expect([(await description()).value, (screen.getByLabelText("Name") as HTMLInputElement).value, (screen.getByLabelText("Code") as HTMLTextAreaElement).value]).toEqual(["Makes a text loud.", "shout", code])
  expect(sent.filter((s) => s.path.startsWith("/v1/tools"))).toEqual([])
  attempt = { ok: false, result: null, stdout: "", error: "AttributeError: uper", line: 2, ms: 3 }
  type(within(document.getElementById("try")!).getByRole("textbox"), "a")
  await click(tries())
  script = [["tool_read", {}], ["tool_write", { old: "uper", new: "upper" }], "It was a typing error."]
  await click(await screen.findByRole("button", { name: "Have the assistant repair it" }))
  await screen.findByText("Change by the assistant")
  await screen.findByText("It was a typing error.")
  expect(questions.at(-1)).not.toContain("AttributeError")             // the error is data, no words of the user's
  expect(button("Create tool").disabled).toBe(true)
  await click(button("Accept"))
  expect((screen.getByLabelText("Code") as HTMLTextAreaElement).value).toContain("upper")
  await click(button("Create tool"))
  await waitFor(() => expect(sent.at(-1)).toMatchObject({ method: "PUT", path: "/v1/tools/internal_shout" }))
})

test("Undo of the first draft goes back to the question, with the words still there", async () => {
  script = [["tool_write", { name: "x1", description: "X.", params: [], code: "def run():\n    return 1\n" }], "Done."]
  open("/tools/new")
  type(await screen.findByLabelText("What should it do?"), "Something")
  await click(button("Write it for me"))
  await screen.findByText("Written by the assistant")
  await screen.findByText("Done.")
  await click(button("Undo"))
  expect((await screen.findByLabelText("What should it do?") as HTMLTextAreaElement).value).toBe("Something")
})

test("every start is a whole tool: nothing is missing, its code takes its parameters, and it can be tried at once", async () => {
  for (const s of STARTS) {
    const d = draftOf({ ...s.tool, name: `internal_${s.tool.name}` })
    expect([problems(d, []), driftOf(signatureOf(d.code), d.params), argsOf(s.tool.params, s.values).errors]).toEqual([{}, [], {}])
  }
  open("/tools/new")
  await click(await screen.findByRole("button", { name: /Read a web page/ }))
  await click(tries())
  expect(sent[0]).toMatchObject({ path: "/v1/tools/try", body: { kind: "system", args: { url: "https://example.com" }, timeout_s: null, memory_mib: null, cpus: null } })
})

test("a try on its way can be stopped, and ends when the page is left", async () => {
  hold = true
  const router = open("/tools/new")
  await click(await screen.findByRole("button", { name: /Run a command/ }))
  await click(tries())
  await screen.findByText(/Running for/)
  await click(button("Stop"))
  await screen.findByText(/Stopped after/)
  expect(stopped).toBe(true)
  stopped = false
  await click(tries())
  cleanup()
  expect([stopped, router.state.location.pathname]).toEqual([true, "/tools/new"])
})

test("where the code and the list differ, one button takes the list from the code", async () => {
  open("/tools/internal_price")
  await description()
  type(screen.getByLabelText("Code"), "def run(symbol: str, currency: str):\n    return symbol\n")
  expect([screen.getByText("The code needs currency, which is not in this list."), screen.getByText("The code does not take days.")]).toHaveLength(2)
  await click(button("Take them from the code"))
  const names = [...document.querySelectorAll<HTMLInputElement>('li:not([data-ghost]) input[aria-label^="Name of parameter"]')].map((i) => i.value)          // a row that leaves is still seen going
  expect(names).toEqual(["symbol", "currency"])
  expect((screen.getByLabelText("What symbol is") as HTMLInputElement).value).toBe("ticker, such as NVDA")
  expect(screen.queryByText(/^The code/)).toBeNull()
})

test("the system kind says what anyone who can open the page can do", async () => {
  open("/tools/new")
  await click(await screen.findByRole("button", { name: "Empty" }))
  await click(screen.getByRole("radio", { name: /System command line/ }))
  expect(screen.getByText(/Anyone who can open this page can run commands on this machine as the low-privilege user basalt-tools/)).toBeTruthy()
})

test("an older version comes back as a new one, and asks when that replaces unsaved text", async () => {
  open("/tools/internal_price")
  type(await description(), "Half written")
  await click(button("Versions"))
  await click(await screen.findByRole("button", { name: "Restore version 2" }))
  expect(sent).toEqual([])
  const asked = await screen.findByRole("dialog", { name: "Restore version 2?" })
  await click(within(asked).getByRole("button", { name: "Restore version 2" }))
  expect(sent).toEqual([{ method: "POST", path: "/v1/tools/internal_price/restore", body: { rev: 2 } }])
  await waitFor(async () => expect((await description()).value).toContain("closing prices"))
})

test("a delete asks first, and names the aliases that lose the tool", async () => {
  open("/tools/internal_price")
  await description()
  await click(button("Delete tool"))
  const asked = await screen.findByRole("dialog")
  expect(asked.textContent).toContain("m-trader")
  expect(sent).toEqual([])
  await click(within(asked).getByRole("button", { name: "Delete tool" }))
  expect(sent.map((s) => [s.method, s.path])).toEqual([["DELETE", "/v1/tools/internal_price"]])
})

test("the last runs, of all tools or of one", async () => {
  open("/tools/runs")
  expect((await screen.findAllByText(/requested URL returned error/)).length).toBeGreaterThan(0)
  const sums = () => screen.queryAllByText("expr: 188.4 / 171.9 - 1").length      // in the row and in what it opens
  expect(sums()).toBeGreaterThan(0)
  await act(async () => { await new Promise((r) => setTimeout(r, 200)) })
  expect(asked.filter((p) => p.startsWith("/v1/tools/runs")).length).toBeLessThan(3)      // no answer starts the next question at once
  type(screen.getByLabelText("Which tool"), "internal_price")
  await waitFor(() => expect(sums()).toBe(0))
  expect(screen.getAllByText("symbol: NVDAA").length).toBeGreaterThan(0)
})

test("leaving with unsaved text asks", async () => {
  const router = open("/tools/internal_price")
  type(await description(), "Half written")
  await click(screen.getByRole("link", { name: /All tools/ }))
  await screen.findByText("What you changed here is not saved yet.")
  expect(router.state.location.pathname).toBe("/tools/internal_price")
})

test("with the assistant away nothing is asked, and an empty tool takes over the words", async () => {
  away = true
  open("/tools/new")
  type(await screen.findByLabelText("What should it do?"), "Count words")
  await screen.findByText(/The assistant is away/)
  expect(button("Write it for me").disabled).toBe(true)
  await click(button("Empty"))
  expect((await description()).value).toBe("Count words")
})
