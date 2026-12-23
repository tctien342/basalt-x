/** The Training view against a fake fetch: what it shows without a server for it, and what it sends. */
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { createMemoryRouter, RouterProvider } from "react-router"
import { afterEach, beforeEach, describe, expect, it } from "bun:test"

import { TooltipProvider } from "@/components/ui/tooltip"
import { runTool } from "@/features/chat/tools"
import { HubToken } from "@/features/engine/token"
import ModelsPage from "@/features/models"
import { detail, overview, REPORT, summary } from "./fixtures"

let writes: { path: string; body: any }[] = [], reads: Record<string, unknown> = {}
const realFetch = globalThis.fetch
const json = (data: unknown, status = 200) => new Response(JSON.stringify(data), { status, headers: { "Content-Type": "application/json" } })

beforeEach(() => {
  writes = []; reads = {}
  globalThis.fetch = (async (path: string, init: RequestInit = {}) => {
    if (init.method === "POST") {
      writes.push({ path, body: init.body ? JSON.parse(String(init.body)) : undefined })
      return json(path === "/v1/train/jobs" ? { ...summary("new-job"), state: "draft" } : {})
    }
    return path in reads ? json(reads[path]) : json({ error: { message: "not found" } }, 404)
  }) as typeof fetch
})
afterEach(() => { cleanup(); globalThis.fetch = realFetch })

function open(path: string) {
  const router = createMemoryRouter([{ path: "/models/:section?/:name?", element: <ModelsPage /> }], { initialEntries: [path] })
  render(<TooltipProvider><RouterProvider router={router} /></TooltipProvider>)
  return router
}
const click = async (el: Element) => { await act(async () => { fireEvent.click(el) }) }
const button = (name: string | RegExp) => screen.getByRole("button", { name }) as HTMLButtonElement
const type = (el: Element, value: string) => fireEvent.change(el, { target: { value } })

describe("training view", () => {
  it("says so on a server without training", async () => {
    open("/models/training")
    expect(await screen.findByText("This server cannot train adapters yet")).toBeDefined()
    expect(button("New training").disabled).toBe(true)
  })
  it("gives the server's reason when training is not set up", async () => {
    reads["/v1/train"] = overview([], { available: false, reason: "No training folder is configured." })
    open("/models/training")
    expect(await screen.findByText("No training folder is configured.")).toBeDefined()
  })
  it("reorders and switches the night queue", async () => {
    reads["/v1/train"] = overview([summary("a", { state: "queued" }), summary("b", { state: "queued" })], { queue: ["a", "b"] })
    open("/models/training")
    await click(await screen.findByRole("button", { name: "Start b earlier" }))
    await click(screen.getByRole("switch", { name: "Night queue" }))
    expect(writes).toEqual([{ path: "/v1/train/queue", body: { order: ["b", "a"] } }, { path: "/v1/train/queue", body: { window: { enabled: false } } }])
  })
  it("creates the job from the goal and goes on to the data", async () => {
    reads["/v1/train"] = overview([])
    reads["/v1/train/jobs/new-job"] = detail("new-job", { state: "draft", data: null, prompts: [] })
    const router = open("/models/training/new")
    type(await screen.findByLabelText("Name"), "support-tone")
    expect(button(/Create and go on/).disabled).toBe(true)
    type(screen.getByLabelText("What should the adapter do?"), "Answer politely.")
    await click(button(/Create and go on/))
    await waitFor(() => expect(router.state.location.pathname + router.state.location.search).toBe("/models/training/new-job?step=data"))
    expect(writes).toEqual([{ path: "/v1/train/jobs", body: { name: "support-tone", about: "Answer politely.", data: { source: "none" }, config: {} } }])
    expect(await screen.findByRole("button", { name: "Inspect" })).toBeDefined()
  })
  it("asks before a typed goal is left", async () => {
    reads["/v1/train"] = overview([])
    const router = open("/models/training/new")
    type(await screen.findByLabelText("Name"), "half")
    await click(screen.getByRole("link", { name: /All training/ }))
    await click(within(await screen.findByRole("dialog")).getByRole("button", { name: "Cancel" }))
    expect(router.state.location.pathname).toBe("/models/training/new")
  })
  it("starts or queues from the review", async () => {
    reads["/v1/train"] = overview([summary("a")])
    reads["/v1/train/jobs/a"] = detail("a")
    reads["/v1/train/defaults"] = { config: detail("a").config, estimates: { tok_s: 900 } }
    open("/models/training/a?step=review")
    expect(await screen.findByText(/1,200 rows/)).toBeDefined()
    await click(button("Queue for tonight"))
    await click(button("Start now"))
    expect(writes.map((w) => w.path)).toEqual(["/v1/train/jobs/a/queue", "/v1/train/jobs/a/start"])
  })
  it("shows every dataset of a set with its licence and origin", async () => {
    const origin = { kind: "model", models: ["gpt-4"], quote: "GPT-4 completions", claude: null }
    reads["/v1/train"] = overview([summary("a")])
    reads["/v1/train/jobs/a"] = detail("a", { data: { ...detail("a").data, repo: undefined, source: "mix", synthetic: 3, written_by: "flash", sources: [
      { repo: "o/one", revision: "d".repeat(40), licence: "mit", origin, read: 900, train: 700, eval: 80, dropped: { "answer too short": 120 } },
      { repo: "o/two", revision: "e".repeat(40), licence: null, origin: { kind: "unknown", models: [], quote: null, claude: null }, train: 380, eval: 40 }] } })
    open("/models/training/a?step=data")
    const list = within(await screen.findByRole("list", { name: "Where the rows are from" }))
    expect(list.getByText("780 rows used")).toBeDefined()
    expect(list.getByText(/made by gpt-4, its card says/)).toBeDefined()
    expect(list.getByText(/origin unknown/)).toBeDefined()
    expect(list.getByText("Left out: 120 answer too short")).toBeDefined()
    expect(list.getByText("3 rows written by flash")).toBeDefined()
    expect(screen.getByText(/put together in the chat from 2 datasets/)).toBeDefined()
  })
  it("pauses a run at once, and stops it only after asking", async () => {
    reads["/v1/train"] = overview([summary("a", { state: "running" })])
    reads["/v1/train/jobs/a"] = detail("a", { state: "running", trainer: { phase: "training", step: 40, total_steps: 100, total: 100, loss: 1.8, tok_s: 900, eta_s: 600 }, log_tail: ["step 40 loss 1.8"] })
    open("/models/training/a")
    await click(await screen.findByRole("button", { name: "Pause" }))
    expect(writes.map((w) => w.path)).toEqual(["/v1/train/jobs/a/pause"])
    expect(screen.getByText("Step 40 of 100")).toBeDefined()
    await click(button("Stop"))
    expect(writes).toHaveLength(1)
    await click(within(await screen.findByRole("dialog")).getByRole("button", { name: "Stop training" }))
    expect(writes.at(-1)!.path).toBe("/v1/train/jobs/a/stop")
  })
  it("has no run panel for a job that never ran, only why it waits", async () => {
    reads["/v1/train"] = overview([summary("a", { state: "queued" })])
    reads["/v1/train/jobs/a"] = detail("a", { state: "queued", why: "waiting for the night window", progress: {}, metrics: { train: [], eval: [] }, versions: [] })
    open("/models/training/a")
    expect(await screen.findByText("waiting for the night window")).toBeDefined()
    expect(screen.queryByText("Time left")).toBeNull()
  })
  it("shows a version's report, publishes it and continues from it", async () => {
    reads["/v1/train"] = overview([summary("a", { state: "done", versions: 1 })])
    reads["/v1/train/jobs/a"] = detail("a", { state: "done", versions: [{ v: 1, step: 300, eval_loss: 1.702, adapter_state: null }] })
    reads["/v1/train/jobs/a/report?v=1"] = REPORT
    open("/models/training/a")
    expect(await screen.findByText(REPORT.recommendation)).toBeDefined()
    expect(screen.getByRole("img", { name: "Adapter better 24, About the same 11, Adapter worse 5" })).toBeDefined()
    await click(button("Publish as testing adapter"))
    expect(writes.at(-1)!.path).toBe("/v1/train/jobs/a/versions/1/publish")
    await click(button("Continue training from here"))
    await click(within(await screen.findByRole("dialog")).getByRole("button", { name: "Queue for tonight" }))
    await waitFor(() => expect(writes.at(-1)!.path).toBe("/v1/train/jobs/a/queue"))
    expect(writes.at(-2)).toMatchObject({ path: "/v1/train/jobs/a/edit", body: { config: { init_from: "v1", rank: 16 } } })
  })
})

describe("Hugging Face token", () => {
  it("sends the typed token once and keeps none of it on screen", async () => {
    reads["/v1/engine/secrets"] = { "hf-token": { set: true, hint: "wxyz", checked: null, user_ok: null } }
    render(<TooltipProvider><HubToken /></TooltipProvider>)
    expect(await screen.findByText("Set, ends in wxyz")).toBeDefined()
    const field = screen.getByLabelText("New token") as HTMLInputElement
    expect(field.type).toBe("password")
    type(field, "hf_secret_value")
    await click(button("Replace token"))
    expect(writes).toEqual([{ path: "/v1/engine/secrets", body: { "hf-token": "hf_secret_value" } }])
    await waitFor(() => expect(field.value).toBe(""))
    await click(button("Check token"))
    expect(writes.at(-1)!.path).toBe("/v1/engine/secrets/check")
  })
})

describe("chat tool", () => {
  it("changes a training job only after approval", async () => {
    reads["/v1/train/jobs/a"] = detail("a")
    const asked: string[] = []
    const run = (answer: boolean) => runTool("control_training", JSON.stringify({ id: "a", action: "queue" }), { approve: async (c) => { asked.push(c.what); return answer } })
    expect(await run(false)).toMatchObject({ declined: true })
    expect(writes).toHaveLength(0)
    expect(await run(true)).toMatchObject({ ok: true })
    expect(asked[0]).toBe("Training job a: Queue the job for tonight.")
    expect(writes[0].path).toBe("/v1/train/jobs/a/queue")
  })
})
