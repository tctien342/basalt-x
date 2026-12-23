/** The web search's address against a fake fetch: what the page says, and what it sends. */
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, beforeEach, expect, it } from "bun:test"

import { TooltipProvider } from "@/components/ui/tooltip"
import { WebSearch } from "../search-panel"

const SET = { url: "https://r.example/v1", token: { set: true, hint: "9876" }, sources: ["keenable-search", "codex-search"], tested: 1798036282 }
let writes: { path: string; body: any }[] = [], now: unknown, answer: [unknown, number]
const real = globalThis.fetch
const json = (data: unknown, status = 200) => new Response(JSON.stringify(data), { status, headers: { "Content-Type": "application/json" } })
beforeEach(() => {
  writes = []; now = { search: null }; answer = [{}, 200]
  globalThis.fetch = (async (path: string, init: RequestInit = {}) => {
    if (init.method !== "POST") return now ? json(now) : json({ error: { message: "not found" } }, 404)
    writes.push({ path, body: init.body ? JSON.parse(String(init.body)) : null })
    return json(...answer)
  }) as typeof fetch
})
afterEach(() => { cleanup(); globalThis.fetch = real })
const open = () => render(<TooltipProvider><WebSearch /></TooltipProvider>)
const click = async (name: string) => { await act(async () => { fireEvent.click(screen.getByRole("button", { name })) }) }
const type = async (label: string, value: string) => { await act(async () => { fireEvent.change(screen.getByLabelText(label), { target: { value } }) }) }
const button = (name: string) => screen.getByRole("button", { name }) as HTMLButtonElement

// first: a feed remembers its last answer
it("is not there on an older server", async () => {
  now = null
  const { container } = open()
  await act(async () => { await new Promise((r) => setTimeout(r, 20)) })
  expect(container.textContent).toBe("")
})

it("says that a search leaves the network, tests every source and keeps no token on the page", async () => {
  open()
  await screen.findByText("No search address set")
  screen.getByText(/leaves your network/)
  expect(button("Test and save").disabled).toBe(true)
  await type("Search address", " https://r.example/v1 "); await type("Search token", "sekret")
  answer = [{ search: SET, tried: [{ source: "keenable-search", seconds: 1, results: 3, why: null }, { source: "brave-search", seconds: 0.1, results: 0, why: "brave-search answers HTTP 400" }] }, 200]
  now = { search: SET }
  await click("Test and save")
  await screen.findByText(/The chat can choose: keenable-search, codex-search\./)
  screen.getByText("Not offered, as they gave an error: brave-search.")
  screen.getByText(/token ends in 9876/)
  expect([(screen.getByLabelText("Search token") as HTMLInputElement).value, button("Test and save").disabled]).toEqual(["", true])
  expect(writes).toEqual([{ path: "/v1/web", body: { url: "https://r.example/v1", token: "sekret" } }])
})

it("tests again, says what is wrong by field, and removes after a question", async () => {
  now = { search: SET }
  open()
  answer = [{ error: { message: "no search is possible there" } }, 502]
  await act(async () => { fireEvent.click(await screen.findByRole("button", { name: "Test again" })) })
  await screen.findByText(/no search is possible there/)
  answer = [{ errors: { url: "an address such as http://192.168.1.20:8080" }, error: { message: "x" } }, 400]
  await type("Search address", "nonsense")
  await click("Test and save")
  await screen.findByText("an address such as http://192.168.1.20:8080")
  answer = [{ search: null }, 200]
  await click("Remove search")
  await act(async () => { fireEvent.click(screen.getAllByRole("button", { name: "Remove search" }).at(-1)!) })
  expect(writes.map((w) => [w.path, w.body])).toEqual([["/v1/web/test", {}], ["/v1/web", { url: "nonsense" }], ["/v1/web", { url: null }]])
})
