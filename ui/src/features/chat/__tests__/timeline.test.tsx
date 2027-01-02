// The timeline on the page: what opens, and the button that leaves only what failed. Places, heights and the look were driven in a browser.
import { afterEach, expect, test } from "bun:test"
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react"

import { threads, chat } from "../threads"
import { Trace } from "../timeline"

const real = globalThis.fetch
afterEach(() => { cleanup(); globalThis.fetch = real })

test("a run opens in its place, and the sum of failures leaves only those", async () => {
  threads.fresh()
  const calls = (ok: boolean) => ({ at_s: 0, ms: 5, from: null, to: null, calls: [{ tool: "internal_read", args: '{"path":"/tmp/a.txt"}', ok, result: "x" }] })
  const say = (o: object, finish: string | null = null) => `data: ${JSON.stringify({ choices: [{ delta: {}, finish_reason: finish }], ...o })}\n\n`
  globalThis.fetch = (async (url: string) => (url !== "/v1/chat/completions" ? new Response("{}", { status: 404 })
    : new Response([true, false, true, true, true].map((ok, index) => say({ private_step: { ...calls(ok), index } })).join("") + say({ choices: [{ delta: { content: "ok" }, finish_reason: "stop" }] }) + "data: [DONE]\n\n"))) as typeof fetch
  render(<Trace jobs={[]} />)
  await act(async () => { await chat().send("x") })
  const rows = () => [...document.querySelectorAll("[data-row]")].map((r) => r.textContent)
  expect(rows().length).toBe(3)
  const run = screen.getByRole("button", { name: /read ×3/ }), failed = screen.getByRole("button", { name: "1 failed" })
  expect(run.getAttribute("aria-expanded")).toBe("false")
  fireEvent.click(run)
  expect([run.getAttribute("aria-expanded"), rows().length]).toEqual(["true", 6])
  fireEvent.click(failed)
  expect([failed.getAttribute("aria-pressed"), rows().length]).toEqual(["true", 1])
  expect(rows()[0]).toContain("Failed")
  fireEvent.click(failed)
  expect(rows().length).toBe(6)
})
