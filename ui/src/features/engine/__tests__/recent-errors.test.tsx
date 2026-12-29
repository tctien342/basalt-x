import { act, cleanup, fireEvent, render, screen } from "@testing-library/react"
import { afterAll, expect, test } from "bun:test"
import { MemoryRouter } from "react-router"

import { EngineProvider } from "@/app/engine"
import { RecentErrors } from "../recent-errors"

const frame = { requests: [] as object[] }
const realFetch = globalThis.fetch
globalThis.fetch = (async (url: string) => (String(url).includes("/api/state/stream") ? new Response(`event: state\ndata: ${JSON.stringify(frame)}\n\n`) : Response.json({ lines: [], last: 0 }))) as unknown as typeof fetch
afterAll(() => { cleanup(); globalThis.fetch = realFetch })

test("nothing without an error; a failed request brings the panel and the way to the log", async () => {
  const show = async () => { await act(async () => { render(<EngineProvider><MemoryRouter><RecentErrors /></MemoryRouter></EngineProvider>); await new Promise((r) => setTimeout(r, 40)) }) }
  await show()
  expect(document.body.textContent).toBe("")
  cleanup()
  frame.requests = [{ id: "req-1", finish: "error", time: Date.now() / 1000 - 60, path: "/v1/chat/completions" }]
  await show()
  expect(screen.getByText("req-1 to /v1/chat/completions failed")).toBeTruthy()
  expect(screen.getByRole("link", { name: "Open the log" }).getAttribute("href")).toBe("/engine/log?show=err")
  fireEvent.click(screen.getByRole("link", { name: "Open the log" }))      // read: gone, also after coming back
  expect(document.body.textContent).toBe("")
  cleanup()
  await show()
  expect(document.body.textContent).toBe("")
  cleanup()
  frame.requests.push({ id: "req-2", finish: "error", time: Date.now() / 1000 - 5, path: "/v1/chat/completions" })
  await show()
  expect(screen.getByText("req-2 to /v1/chat/completions failed")).toBeTruthy()
  expect(screen.queryByText("req-1 to /v1/chat/completions failed")).toBeNull()
})
