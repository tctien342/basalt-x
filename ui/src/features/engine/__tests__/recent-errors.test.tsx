import { act, cleanup, render, screen } from "@testing-library/react"
import { afterAll, expect, mock, test } from "bun:test"
import { MemoryRouter } from "react-router"

const frame = { requests: [] as object[] }
mock.module("@/app/engine", () => ({ useEngine: () => ({ frame }) }))
const realFetch = globalThis.fetch
globalThis.fetch = (async () => Response.json({ lines: [], last: 0 })) as unknown as typeof fetch
afterAll(() => { cleanup(); globalThis.fetch = realFetch })

test("nothing without an error; a failed request brings the panel and the way to the log", async () => {
  const { RecentErrors } = await import("../recent-errors")
  const show = async () => { await act(async () => { render(<MemoryRouter><RecentErrors /></MemoryRouter>) }) }
  await show()
  expect(document.body.textContent).toBe("")
  cleanup()
  frame.requests = [{ id: "req-1", finish: "error", time: Date.now() / 1000 - 60, path: "/v1/chat/completions" }]
  await show()
  expect(screen.getByText("req-1 to /v1/chat/completions failed")).toBeTruthy()
  expect(screen.getByRole("link", { name: "Open the log" }).getAttribute("href")).toBe("/engine/log?show=err")
})
