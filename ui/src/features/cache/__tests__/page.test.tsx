/** The page: a reset asks first, sends its own cache alone and holds nothing up; a refusal stands in its row; old and absent servers are said. */
import { act, cleanup, fireEvent, render, screen, within } from "@testing-library/react"
import { afterEach, beforeEach, expect, test } from "bun:test"
import { MemoryRouter } from "react-router"

import { EngineProvider } from "@/app/engine"
import { TooltipProvider } from "@/components/ui/tooltip"
import CachePage from ".."

const realFetch = globalThis.fetch, G = 1024 ** 3
let sent: unknown[] = [], refuse = "", old = false, age: number | undefined, answer: Promise<void> | null
const LIST = { engine: "up", places: { ram: { total: 200 * G, used: 100 * G } }, caches: [
  { key: "chats-ram", place: "ram", bytes: 3 * G, room: 32 * G, entries: 2, most: 8, reset: true },
  { key: "expert-profile", place: "vram", bytes: 24 * G, room: 24 * G, entries: 9, most: 20, note: "learned", reset: true },
  { key: "experts-kept", place: "ram", bytes: 57 * G, room: 57 * G, entries: 20, note: "stays", reset: false },
  { key: "gpu-programs", place: "ssd", bytes: 5, room: 0, entries: 1, reset: false, why: "Unload the model first." }] }
beforeEach(() => {
  sent = []; refuse = ""; old = false; age = undefined; answer = null
  globalThis.fetch = (async (url: string, init?: RequestInit) => {
    if (String(url).includes("/v1/caches/reset")) {
      sent.push(JSON.parse(String(init?.body)))
      await answer
      return refuse ? Response.json({ error: { message: refuse } }, { status: 409 }) : Response.json({ key: "chats-ram", freed: 3 * G })
    }
    if (String(url).includes("/v1/caches") && !old) return Response.json({ ...LIST, as_of_s: age })
    return Response.json({ error: { message: "not found" } }, { status: 404 })
  }) as unknown as typeof fetch
})
afterEach(() => { cleanup(); globalThis.fetch = realFetch })
const open = async () => { await act(async () => { render(<MemoryRouter><TooltipProvider><EngineProvider><CachePage /></EngineProvider></TooltipProvider></MemoryRouter>) }) }
const click = async (el: HTMLElement) => { await act(async () => { fireEvent.click(el) }) }

test("a reset asks once, says what is lost and sends that cache alone", async () => {
  await open()
  await click(screen.getByRole("button", { name: "Reset cache: Conversations in RAM" }))
  const dialog = screen.getByRole("dialog")
  expect(dialog.textContent).toContain('Reset "Conversations in RAM"?')
  expect(dialog.textContent).toContain("read again")
  await click(within(dialog).getByRole("button", { name: "Cancel" }))
  expect(sent).toEqual([])
  await click(screen.getByRole("button", { name: "Reset cache: Conversations in RAM" }))
  await click(within(screen.getByRole("dialog")).getByRole("button", { name: "Reset cache" }))
  expect(sent).toEqual([{ key: "chats-ram" }])
  expect(screen.queryByRole("dialog")).toBeNull()
})
test("while the engine has not taken a reset the row says so, and the page is free", async () => {
  let take = () => {}
  answer = new Promise((r) => { take = r })
  age = 21
  await open()
  expect(document.body.textContent).toContain("As of 21 s ago")
  const button = screen.getByRole("button", { name: "Reset cache: Conversations in RAM" }) as HTMLButtonElement
  await click(button)
  await click(within(screen.getByRole("dialog")).getByRole("button", { name: "Reset cache" }))
  expect([screen.queryByRole("dialog"), button.disabled]).toEqual([null, true])
  expect(document.getElementById("cache-chats-ram")!.textContent).toContain("Being emptied")
  expect((screen.getByRole("button", { name: "Reset cache: Learned expert list" }) as HTMLButtonElement).disabled).toBe(false)
  age = undefined
  await act(async () => { take(); await new Promise((r) => setTimeout(r, 20)) })
  expect(button.disabled).toBe(false)
  expect(document.body.textContent).not.toContain("Being emptied")
  expect(document.body.textContent).not.toContain("As of")
})
test("a refusal stands in the row with its reason", async () => {
  refuse = "expert-profile: a request is running"
  await open()
  await click(screen.getByRole("button", { name: "Reset cache: Learned expert list" }))
  await click(within(screen.getByRole("dialog")).getByRole("button", { name: "Reset cache" }))
  expect(screen.queryByRole("dialog")).toBeNull()
  expect(within(document.getElementById("cache-expert-profile")!).getByRole("alert").textContent).toContain("a request is running")
})
test("what cannot be emptied has no button, but its reason or its setting", async () => {
  await open()
  expect(screen.getAllByRole("button", { name: /^Reset cache:/ })).toHaveLength(2)
  expect(document.body.textContent).toContain("Unload the model first.")
  expect(screen.getByRole("link", { name: "Fast restart" }).getAttribute("href")).toContain("/engine/settings")
})
test("closing the question gives the focus back to its button", async () => {
  await open()
  const button = screen.getByRole("button", { name: "Reset cache: Conversations in RAM" })
  button.focus()
  await click(button)
  expect(screen.getByRole("dialog").contains(document.activeElement)).toBe(true)
  await click(within(screen.getByRole("dialog")).getByRole("button", { name: "Cancel" }))
  await act(async () => { await new Promise((r) => setTimeout(r, 20)) })   // the dialog hands the focus back one task later
  expect(document.activeElement?.getAttribute("aria-label")).toBe("Reset cache: Conversations in RAM")
})
