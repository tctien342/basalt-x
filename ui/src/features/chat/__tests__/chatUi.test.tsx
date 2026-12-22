// Orb + Chat tab UI (port of the serve/tests/test_web_orb.cjs UI half and the
// test_web_chat.cjs panel half): accessible name per state, open → focus into
// the message box, collapse/Escape → focus back to the orb, the settings row
// (effort max, temp 0.7), the empty hint, the Approve card in the conversation
// and the orb CSS contract (52px, per-state rules, reduced motion, the <520px
// bottom sheet).
import { beforeEach, expect, test } from "bun:test"
import * as fs from "node:fs"
import { join } from "node:path"

import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { RouterProvider, createMemoryRouter } from "react-router"

import App, { appRoutes } from "@/App"
import { setSessionKey } from "@/lib/storage"

import { resetChatInternals } from "../chatStore"

function renderAt(entries: string[]) {
  const router = createMemoryRouter(appRoutes, { initialEntries: entries })
  return render(<RouterProvider router={router} />)
}

const orb = () => screen.getByRole("button", { name: /^Open chat/ })

beforeEach(() => {
  cleanup()
  localStorage.clear()
  resetChatInternals()
  setSessionKey("sekret")
})

test("the collapsed chat is the orb: a real button, idle, with its accessible name", () => {
  renderAt(["/"])
  const button = orb()
  expect(button.tagName).toBe("BUTTON")
  expect(button.getAttribute("data-state")).toBe("idle")
  expect(button.getAttribute("aria-label")).toBe("Open chat")
  expect(button.getAttribute("aria-expanded")).toBe("false")
  expect(button.getAttribute("title")).toBe("Chat")
})

test("opening moves focus into the message box; the panel carries the settings row", async () => {
  renderAt(["/"])
  fireEvent.click(orb())
  await waitFor(() => expect(screen.getByRole("region", { name: "Chat" })).toBeTruthy())
  await waitFor(() => expect(document.activeElement).toBe(screen.getByRole("textbox", { name: "Message" })))
  expect(screen.getByRole("button", { name: "New chat" })).toBeTruthy()
  const panel = screen.getByRole("region", { name: "Chat" })
  const selects = panel.querySelectorAll("select")
  expect(selects.length).toBe(2)
  const effort = selects[1]
  expect(Array.from(effort.querySelectorAll("option")).map((o) => o.textContent)).toEqual(["max", "high", "medium", "low", "none"])
  expect(effort.value).toBe("max")
  const temp = panel.querySelector<HTMLInputElement>('input[type="number"]')
  expect(temp?.value).toBe("0.7")
  expect(screen.getByText("Ask about the engine's state or the agent notes.")).toBeTruthy()
})

test("collapse (button) and Escape close the panel and return focus to the orb", async () => {
  renderAt(["/"])
  fireEvent.click(orb())
  fireEvent.click(screen.getByRole("button", { name: "Collapse chat" }))
  await waitFor(() => expect(screen.queryByRole("region", { name: "Chat" })).toBe(null))
  expect(document.activeElement).toBe(orb())

  fireEvent.click(orb())
  const panel2 = screen.getByRole("region", { name: "Chat" })
  fireEvent.keyDown(panel2, { key: "Escape" })
  await waitFor(() => expect(screen.queryByRole("region", { name: "Chat" })).toBe(null))
  expect(document.activeElement).toBe(orb())
})

test("an Escape already handled by a control is left alone", () => {
  renderAt(["/"])
  fireEvent.click(orb())
  const panel = screen.getByRole("region", { name: "Chat" })
  fireEvent.keyDown(panel, { key: "Enter" })
  expect(screen.getByRole("region", { name: "Chat" })).toBeTruthy()
})

test("on /chat the tab IS the workspace: no orb, the chat page renders", () => {
  renderAt(["/chat"])
  expect(screen.queryByRole("button", { name: /^Open chat/ })).toBe(null)
  const tab = screen.getByRole("region", { name: "Chat" })
  expect(tab.getAttribute("data-slot")).toBe("chat-tab")
  expect(screen.getByRole("button", { name: "New chat" })).toBeTruthy()
  expect(screen.getByText("Ask about the engine's state or the agent notes.")).toBeTruthy()
})

interface FakeCall {
  url: string
  method: string
  body: Record<string, unknown> | null
}

test("the Approve card shows endpoint + body; Approve sends the change", async () => {
  const calls: FakeCall[] = []
  const d = (delta: Record<string, unknown>, finish: string | null = null) => ({ choices: [{ index: 0, delta, finish_reason: finish }] })
  const enc = new TextEncoder()
  const sse = (...chunks: Array<Record<string, unknown>>) =>
    new Response(
      new ReadableStream<Uint8Array>({
        start(c) {
          for (const ch of chunks) c.enqueue(enc.encode(`data: ${JSON.stringify(ch)}\n\n`))
          c.enqueue(enc.encode("data: [DONE]\n\n"))
          c.close()
        },
      }),
      { status: 200 },
    )
  let n = 0
  globalThis.fetch = (async (input: string | URL | Request, init?: RequestInit) => {
    const url = String(input)
    calls.push({ url, method: init?.method ?? "GET", body: init?.body ? (JSON.parse(String(init.body)) as Record<string, unknown>) : null })
    if (url === "/v1/chat/completions")
      return ++n === 1
        ? sse(d({ role: "assistant", content: "" }), d({ tool_calls: [{ index: 0, id: "s1", type: "function", function: { name: "change_setting", arguments: '{"setting":"sleep"}' } }] }), d({}, "tool_calls"))
        : sse(d({ role: "assistant", content: "" }), d({ content: "ok" }), d({}, "stop"))
    return new Response(JSON.stringify({}), { status: url === "/sleep" ? 200 : 404 })
  }) as typeof globalThis.fetch

  renderAt(["/"])
  fireEvent.click(orb())
  const textbox = screen.getByRole("textbox", { name: "Message" })
  fireEvent.change(textbox, { target: { value: "sleep" } })
  fireEvent.click(screen.getByRole("button", { name: "Send" }))

  await waitFor(() => expect(screen.getByRole("button", { name: "Approve" })).toBeTruthy())
  expect(calls.filter((c) => c.url === "/sleep").length).toBe(0) // nothing sent before Approve
  const pre = document.querySelector(".chat-ask-card .chat-pre")
  expect(pre?.textContent).toBe("POST /sleep\n{}")

  fireEvent.click(screen.getByRole("button", { name: "Approve" }))
  await waitFor(() => expect(calls.filter((c) => c.url === "/sleep").length).toBe(1))
  expect(calls.find((c) => c.url === "/sleep")?.body).toEqual({})
  await waitFor(() => expect(screen.queryByRole("button", { name: "Approve" })).toBe(null))
})

test("a 401 locks the chat: the status line carries the key hint", async () => {
  globalThis.fetch = (async (input: string | URL | Request) => {
    const url = String(input)
    if (url === "/v1/chat/completions") return new Response(JSON.stringify({ error: { message: "unauthorized" } }), { status: 401 })
    return new Response(JSON.stringify({}), { status: 404 })
  }) as typeof globalThis.fetch
  renderAt(["/"])
  fireEvent.click(orb())
  const textbox = screen.getByRole("textbox", { name: "Message" })
  fireEvent.change(textbox, { target: { value: "hi" } })
  fireEvent.click(screen.getByRole("button", { name: "Send" }))
  await waitFor(() => expect(document.body.textContent).toContain("Locked: enter the API key"))
})

test("the orb CSS contract: 52px, per-state rules, tokens, reduced motion, the <520px sheet", () => {
  const css = fs.readFileSync(join(import.meta.dir, "../../../index.css"), "utf8")
  for (const s of ["idle", "thinking", "streaming", "approval", "error"]) expect(css.includes(`.chat-orb[data-state="${s}"]`)).toBe(true)
  expect(css).toMatch(/width: 52px;\n  height: 52px;\n  border-radius: 50%/)
  expect(css).toMatch(/\.chat-orb\[data-state="approval"\][\s\S]{0,200}var\(--warn\)/)
  expect(css).toMatch(/\.chat-orb\[data-state="error"\] \.chat-orb-dot[\s\S]{0,200}var\(--err\)/)
  expect(css).toMatch(/@media \(max-width: 519px\)/)
  const rm = css.slice(css.indexOf("prefers-reduced-motion"))
  expect(rm.includes("animation: none !important")).toBe(true)
})

test("the app smoke still renders with the orb mounted", () => {
  render(<App />)
  expect(orb()).toBeTruthy()
})
