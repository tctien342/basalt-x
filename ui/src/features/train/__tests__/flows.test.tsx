/** The Training view against a fake fetch: what it shows without a server for it, and what it sends. */
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { createMemoryRouter, RouterProvider } from "react-router"
import { afterEach, beforeEach, describe, expect, it } from "bun:test"

import { TooltipProvider } from "@/components/ui/tooltip"
import { runTool } from "@/features/chat/tools"
import { toolLine } from "@/features/chat/words"
import { Tokens } from "@/features/engine/token"
import ModelsPage from "@/features/models"
import SourcesPage from "@/features/knowledge"
import SkillsPage from "@/features/models/SkillsPage"
import { showOf } from "@/scene/feed"
import type { Overview } from "../domain"
import { CONFIG, DEFAULTS, detail, overview, PLAN, REPORT, summary } from "./fixtures"
import { pickOption } from "../../../test-select"

let answers: Record<string, unknown> = {}, writes: { path: string; body: any }[] = [], reads: Record<string, unknown> = {}, checks: any[] = [], refusal: unknown = null
/** The server's answer to the settings as they are typed. */
let check: (config: any) => [data: unknown, status?: number] = () => [{ plan: PLAN }]
const realFetch = globalThis.fetch
const json = (data: unknown, status = 200) => new Response(JSON.stringify(data), { status, headers: { "Content-Type": "application/json" } })

beforeEach(() => {
  answers = {}; writes = []; reads = {}; checks = []; refusal = null; check = () => [{ plan: PLAN }]
  globalThis.fetch = (async (path: string, init: RequestInit = {}) => {
    if (path === "/v1/train/jobs/a/check") {
      const { config } = JSON.parse(String(init.body))
      checks.push(config)
      return json(...check(config))
    }
    if (init.method === "POST") {
      writes.push({ path, body: init.body ? JSON.parse(String(init.body)) : undefined })
      if (refusal && /\/(edit|start)$/.test(path)) return json(refusal, 400)
      return json(path in answers ? answers[path] : path === "/v1/train/jobs" ? { ...summary("new-job"), state: "draft" } : {})
    }
    return path in reads ? json(reads[path]) : json({ error: { message: "not found" } }, 404)
  }) as typeof fetch
})
afterEach(() => { cleanup(); globalThis.fetch = realFetch })

function open(path: string) {
  const router = createMemoryRouter([{ path: "/models/:section?/:name?", element: <ModelsPage /> }, { path: "/knowledge/:id?", element: <SourcesPage /> }, { path: "/skills/:id?", element: <SkillsPage /> }], { initialEntries: [path] })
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
  it("shows the file that a job has, and how to read it, when the page is opened again", async () => {
    reads["/v1/train"] = overview([summary("filed", { data: { source: "upload", rows: null, blocks: 0, tests: 0 } })])
    reads["/v1/train/jobs/filed"] = detail("filed", { state: "draft", data: { source: "upload", file: "chats.jsonl", raw_rows: 120, columns: ["question", "answer"], preview: [{ question: "Mấy giờ?", answer: "Ba giờ" }], mapping_guess: { user: "question", assistant: "answer" } } })
    open("/models/training/filed?step=data")
    expect((await screen.findByRole("status", { name: "" })).textContent).toBe("File: chats.jsonl")
    expect(screen.getByText("120 rows")).toBeDefined()
    expect(screen.getByRole("list", { name: "The first rows as chats" }).textContent).toContain("Ba giờ")
    await click(button("Prepare data"))
    expect(writes.at(-1)).toEqual({ path: "/v1/train/jobs/filed/data", body: { mapping: { user: "question", assistant: "answer" }, eval_share: 0.1 } })
  })
  it("draws the way of each job in the list", async () => {
    reads["/v1/train"] = overview([summary("new", { state: "draft", versions: 0, adapter: null, data: { source: "upload", rows: null, blocks: 0, tests: 0 } }), summary("used", { state: "done", versions: 1, adapter: "tone", data: { source: "hf", rows: 9, blocks: 2, tests: 3 } })])
    open("/models/training")
    await screen.findByRole("link", { name: "used" })
    expect((await screen.findAllByRole("img", { name: /^Stage/ })).map((i) => i.getAttribute("aria-label"))).toEqual(["Stage 1 of 7", "Stage 7 of 7"])
  })
  it("asks before a typed goal is left", async () => {
    reads["/v1/train"] = overview([])
    const router = open("/models/training/new")
    type(await screen.findByLabelText("Name"), "half")
    await click(screen.getByRole("link", { name: /All training/ }))
    await click(within(await screen.findByRole("dialog")).getByRole("button", { name: "Cancel" }))
    expect(router.state.location.pathname).toBe("/models/training/new")
  })
  it("prepares an uploaded file with the owner's script instead of columns", async () => {
    const text = "def prepare(row): return row", last = { sha: "s", at: 1, error: null, in: 1, out: 1, left_out: 0, failed: 0, errors: [], check: { kept: 1, dropped: {}, why: null }, rows: [] }
    reads["/v1/scripts?for=lora&repo=o%2Fx&config=default&split=train"] = { version: 1, blocks: [{ id: "b1", name: "", text, workers: 8 }], batch: { min: 0, max: 9, default: 0 }, sha: "s", by: "owner", at: 1, last, kept: null, problem: null, workers: { min: 1, max: 24, default: 8 }, asks: { row: { min: 1, max: 50, default: 4 }, run: { min: 1, max: 100000, default: 5000 } } }
    reads["/v1/train/jobs/a"] = detail("a", { state: "draft", data: { source: "hf", repo: "o/x" } })
    answers["/v1/train/data/inspect"] = { configs: ["default"], splits: ["train"], columns: ["q", "a"], rows: 9, preview: [], revision: "abcdef0123" }
    open("/models/training/a?step=data")
    await click(await screen.findByRole("button", { name: "Inspect" }))
    await click(await screen.findByRole("button", { name: "Prepare with blocks" }))
    await click(await screen.findByRole("button", { name: "Use these blocks" }))
    await click(button("Prepare data"))
    expect(writes.at(-1)).toEqual({ path: "/v1/train/jobs/a/data", body: { script: { blocks: [{ id: "b1", name: "", text, workers: 8 }] }, eval_share: 0.1 } })
  })
  it("goes through the steps one by one: a job without a test set does not open at its review", async () => {
    reads["/v1/train"] = overview([summary("steps")])
    reads["/v1/train/jobs/steps"] = detail("steps", { prompts: [] })
    open("/models/training/steps")
    expect((await screen.findByRole("button", { name: /Test set/, current: "step" }))).toBeDefined()
  })
  it("keeps a dataset that was looked at, and names what is not learnt from", async () => {
    reads["/v1/train"] = overview([summary("looked")])
    reads["/v1/train/jobs/looked"] = detail("looked", { state: "draft", data: { source: "none" } })
    const seen = { configs: ["default"], splits: ["test", "train"], columns: ["instruction", "context", "response", "category"], rows: 9, preview: [{ instruction: "Who?", context: "Mira wrote it", response: "Mira" }], revision: "abcdef0123" }
    answers["/v1/train/data/inspect"] = seen
    answers["/v1/train/jobs/looked/edit"] = {}
    open("/models/training/looked?step=data")
    fireEvent.change(await screen.findByLabelText("Dataset"), { target: { value: "o/x" } })
    await click(button("Inspect"))
    expect(writes.at(-1)).toEqual({ path: "/v1/train/jobs/looked/edit", body: { data: { source: "hf", repo: "o/x", config: "default", split: "train", revision: "abcdef0123" } } })
    expect(screen.getByText(/Not learnt from/).textContent).toContain("context, category. context looks like the text a prompt is about")
    await click(button("Put it behind the prompt"))
    expect((screen.getByLabelText("Text it is about (optional)") as HTMLSelectElement).value).toBe("context")
    expect(screen.getByRole("list", { name: "The first rows as chats" }).textContent).toContain("Mira wrote it")
    await click(button("Prepare data"))
    expect(writes.at(-1)!.body).toMatchObject({ mapping: { user: "instruction", input: "context", assistant: "response" } })
    cleanup(); writes.length = 0; reads["/v1/train"] = overview([summary("again")])
    reads["/v1/train/jobs/again"] = detail("again", { state: "draft", data: { source: "hf", repo: "o/x", config: "default", split: "train" } })
    open("/models/training/again?step=data")
    expect(await screen.findByText(/Not learnt from/)).toBeDefined()
  })
  it("leads only to parts that are there", async () => {
    reads["/v1/train"] = overview([summary("fresh", { state: "queued" })])
    reads["/v1/train/jobs/fresh"] = detail("fresh", { state: "queued", versions: [], progress: null, metrics: null })
    open("/models/training/fresh")
    const way = await screen.findByRole("navigation", { name: "From the data to its use" })
    expect([...way.querySelectorAll("li button")].map((b) => b.textContent).filter((t) => /^(Training|Test[^ ])/.test(t!))).toEqual([])
  })
  it("shows the whole way of a finished job", async () => {
    reads["/v1/train"] = overview([summary("way", { state: "done" })])
    reads["/v1/train/jobs/way"] = detail("way", { state: "done", adapter: "tone", versions: [{ v: 1, report: REPORT }] })
    reads["/v1/train/jobs/way"] = detail("way", { state: "done", adapter: "tone", versions: [{ v: 1, report: REPORT, adapter_state: "testing" }] })
    const router = open("/models/training/way"), way = await screen.findByRole("navigation", { name: "From the data to its use" })
    expect([...way.querySelectorAll("li")].map((l) => l.textContent)).toEqual(["Dataorg/data", "Blocksnone, rows go through as they are", "Check and split1,080 to learn from, 120 to check", "Test set2 prompts", "Trainingdone", "Testbetter in 24, worse in 5", "In usein the library as tone"])
    await click(button(/^Test set/))
    expect(router.state.location.search).toBe("?step=test")
  })
  it("starts or queues from the review", async () => {
    reads["/v1/train"] = overview([summary("a")])
    reads["/v1/train/jobs/a"] = detail("a")
    open("/models/training/a?step=review")
    expect(await screen.findByText(/1,200 rows/)).toBeDefined()
    expect(screen.getByText("Attention layers and recurrent (GDN) layers")).toBeDefined()
    expect(screen.getByText(/rank 16, alpha 32, learning rate 0.0001, 3 passes/)).toBeDefined()
    expect(screen.getByText(/290 steps at 136 tokens a second/)).toBeDefined()
    await click(button("Queue for tonight"))
    await click(button("Start now"))
    expect(writes.map((w) => w.path)).toEqual(["/v1/train/jobs/a/queue", "/v1/train/jobs/a/start"])
  })
  it("draws the settings from the server's description, asks it with every change and saves only what changed", async () => {
    reads["/v1/train"] = overview([summary("a")])
    reads["/v1/train/jobs/a"] = detail("a")
    reads["/v1/train/defaults"] = DEFAULTS
    check = (c) => c.rank === 99 ? [{ errors: { rank: "a whole number from 1 to 64" }, error: { message: "rank" } }, 400]
      : [{ plan: { ...PLAN, steps: 111, warnings: c.targets ? [{ key: "targets", message: "Test other languages too." }] : [] } }]
    const router = open("/models/training/a?step=settings")
    const head = await screen.findByRole("checkbox", { name: /Output layer/ }) as HTMLInputElement
    expect([head.checked, (screen.getByRole("checkbox", { name: /Attention layers/ }) as HTMLInputElement).checked]).toEqual([false, true])
    expect(screen.queryByLabelText("Schedule")).toBeNull()
    type(screen.getByLabelText("Rank"), "99")
    expect(await screen.findByText("A whole number from 1 to 64")).toBeDefined()
    expect(button(/Save and review/).disabled).toBe(true)
    type(screen.getByLabelText("Rank"), "8")
    await click(head)
    type(screen.getByLabelText("Stop early after"), "2")
    expect(await screen.findByText("Test other languages too.")).toBeDefined()
    expect(screen.getByText(/111 steps/)).toBeDefined()
    await waitFor(() => expect(checks.at(-1)).toEqual({ rank: 8, targets: ["attention", "gdn", "lm_head"], "early_stop.patience": 2 }))
    await waitFor(() => expect(button(/Save and review/).disabled).toBe(false))
    expect(writes).toHaveLength(0)
    await click(button(/Save and review/))
    await waitFor(() => expect(router.state.location.search).toBe("?step=review"))
    expect(writes).toEqual([{ path: "/v1/train/jobs/a/edit", body: { config: checks.at(-1) } }])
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
    reads["/v1/scripts?for=lora&job=a"] = { version: 1, blocks: [{ id: "b1", name: "Balance", text: "def prepare_rows(rows): return rows", batch: 0, workers: 1 }], batch: { min: 0, max: 9, default: 0 }, sha: "s", by: "owner", at: 1, last: { sha: "s", at: 1, error: null, in: 1, out: 1, left_out: 0, failed: 0, errors: [], check: { kept: 1, dropped: {}, why: null }, rows: [] }, kept: null, problem: null, workers: { min: 1, max: 24, default: 8 }, asks: { row: { min: 1, max: 50, default: 4 }, run: { min: 1, max: 100000, default: 5000 } } }
    await click(button("Prepare all rows with blocks"))
    await click(await screen.findByRole("button", { name: "Use and prepare" }))
    expect(writes.at(-1)).toMatchObject({ path: "/v1/train/jobs/a/data", body: { script: { blocks: [{ id: "b1", name: "Balance" }] } } })
    expect(list.getByText("3 rows written by flash")).toBeDefined()
    expect(screen.getByText(/Put together in the chat from 2 datasets/)).toBeDefined()
  })
  it("keeps the blocks over a set at hand when they left nothing", async () => {
    const why = "the blocks over all rows left none that can be used"
    reads["/v1/train"] = overview([summary("a")])
    reads["/v1/train/jobs/a"] = detail("a", { state: "draft", why, data: { ...detail("a").data, repo: undefined, source: "mix", rows: 0, train: 0, eval: 0, script: { blocks: [{ id: "b1", name: "", text: "def prepare(row): return None", workers: 1 }], sha: "s" }, sources: [] } } as never)
    open("/models/training/a?step=data")
    expect(await screen.findByRole("button", { name: "Change the blocks over all rows" })).toBeDefined()
    expect(screen.getAllByText(new RegExp(why, "i")).length).toBeGreaterThan(0)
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
  it("shows a knowledge pack's job without the steps of a LoRA", async () => {
    const pack = { pack: true, plan: null, config: { targets: ["ple_rows"] }, data: { source: "knowledge", of: "next", train: 26, eval: 2 } }
    reads["/v1/train"] = overview([summary("a", { state: "running", pack: true, progress: { step: 3, total: 40, eta_s: 600, names: { all: 40, learnt: 31 } } })])
    reads["/v1/train/jobs/a"] = detail("a", { ...pack, state: "running", versions: [], trainer: { step: 3, total_steps: 40, eta_s: 600, names: { all: 40, learnt: 31 } } })
    open("/models/training/a?step=settings")
    expect(await screen.findByText("31 of 40")).toBeDefined()
    expect(screen.getByText("Round 3 of at most 40")).toBeDefined()
    expect(screen.getByText(/^at most 10 min/)).toBeDefined()
    expect((screen.getByRole("link", { name: "its source" }) as HTMLAnchorElement).getAttribute("href")).toBe("/knowledge/next")
    for (const name of ["Train again", "Duplicate"]) expect(screen.queryByRole("button", { name })).toBeNull()
    cleanup()
    open("/models/training")
    expect(await screen.findByText("31 of 40 facts memorised")).toBeDefined()
    expect(screen.getByText(/^at most 10 min.* left$/)).toBeDefined()
    cleanup()
    reads["/v1/train/jobs/a"] = detail("a", { ...pack, state: "done", why: "the pack is not in the library: no space left", versions: [{ v: 1, step: 12 }] })
    open("/models/training/a")
    await click(await screen.findByRole("button", { name: "Put it into the library" }))
    expect(writes).toEqual([{ path: "/v1/train/jobs/a/versions/1/publish", body: expect.anything() }])
    for (const name of ["Train again", "Duplicate", /Go on from/, "Publish as testing adapter"]) expect(screen.queryByRole("button", { name })).toBeNull()
    cleanup()
    reads["/v1/train/jobs/a"] = detail("a", { ...pack, state: "done", why: "", trainer: { step: 41, names: { all: 5, learnt: 3 }, reason: "not learnt: x, y" }, versions: [{ v: 1, step: 41, adapter_state: "testing" }] })
    open("/models/training/a")
    expect(await screen.findByText("not learnt: x, y")).toBeDefined()
    expect(screen.getByText("3 of 5")).toBeDefined()
    expect(screen.queryByRole("button", { name: "Put it into the library" })).toBeNull()
  })
  it("shows a version's report, and publishes it", async () => {
    reads["/v1/train"] = overview([summary("a", { state: "done", versions: 1 })])
    reads["/v1/train/jobs/a"] = detail("a", { state: "done", versions: [{ v: 1, step: 300, eval_loss: 1.702, adapter_state: null, trained: { parts: ["Shared experts"], config: { rank: 8, lr: 0.0002 } } }] })
    reads["/v1/train/jobs/a/report?v=1"] = REPORT
    open("/models/training/a")
    expect(await screen.findByText(REPORT.recommendation)).toBeDefined()
    expect(screen.getByText("Trained: Shared experts, with rank 8, learning rate 0.0002.")).toBeDefined()
    expect(screen.getByRole("img", { name: "Adapter better 24, About the same 11, Adapter worse 5" })).toBeDefined()
    await click(button("Publish as testing adapter"))
    expect(writes.at(-1)!.path).toBe("/v1/train/jobs/a/versions/1/publish")
  })
})

describe("the next run of a job with versions", () => {
  const V1 = { v: 1, step: 300, eval_loss: 1.702, adapter_state: null, trained: { parts: ["Shared experts"], config: { rank: 8, targets: ["shared_expert"] } } }
  const V2 = { v: 2, step: 100, eval_loss: 1.5, adapter_state: null, trained: null }
  const done = (config: object = {}, over: object = {}) => {
    reads["/v1/train"] = overview([summary("a", { state: "done", versions: 2 })])
    reads["/v1/train/jobs/a"] = detail("a", { state: "done", versions: [V1, V2], config: { ...CONFIG, ...config }, ...over })
    reads["/v1/train/jobs/a/report?v=1"] = reads["/v1/train/jobs/a/report?v=2"] = REPORT
    reads["/v1/train/defaults"] = DEFAULTS
  }
  const rank = () => screen.getByLabelText("Rank") as HTMLInputElement
  const part = (name: RegExp) => screen.getByRole("checkbox", { name }) as HTMLInputElement

  it("goes on from a version in the same setup, with its parts and rank fixed, and saves them with it", async () => {
    done()
    const router = open("/models/training/a")
    await click(await screen.findByRole("button", { name: "v1" }).catch(() => screen.getByRole("radio", { name: "v1" })))
    await click(await screen.findByRole("button", { name: "Go on from v1" }))
    expect(router.state.location.search).toBe("?step=settings&from=v1")
    expect((await screen.findByLabelText("Start from") as HTMLSelectElement).value).toBe("v1")
    expect([rank().value, rank().disabled, part(/Shared experts/).checked, part(/Attention/).checked]).toEqual(["8", true, true, false])
    expect(part(/Attention/).closest("fieldset")!.disabled).toBe(true)
    expect(screen.getByText("Fixed at 8: version 1 was trained with it.")).toBeDefined()
    expect(screen.getByText("Fixed: version 1 was trained with these parts.")).toBeDefined()
    // back to the base model: the job's own again, and free
    await pickOption(screen.getByLabelText("Start from"), "")
    expect([rank().value, rank().disabled, part(/Attention/).checked]).toEqual(["16", false, true])
    await pickOption(screen.getByLabelText("Start from"), "v2")
    expect(screen.getByText(/Its report does not say/)).toBeDefined()
    expect(rank().disabled).toBe(false)
    await pickOption(screen.getByLabelText("Start from"), "v1")
    await click(button(/Save and review/))
    await waitFor(() => expect(router.state.location.search).toBe("?step=review"))
    expect(writes).toEqual([{ path: "/v1/train/jobs/a/edit", body: { config: { rank: 8, targets: ["shared_expert"], init_from: "v1" } } }])
    expect(checks.at(-1)).toEqual(writes[0].body.config)
  })
  it("trains again from the base model, and leaves the setup once the run is queued", async () => {
    done({ init_from: "v1", rank: 8, targets: ["shared_expert"] })
    const router = open("/models/training/a")
    await click(await screen.findByRole("button", { name: "Train again" }))
    expect((await screen.findByLabelText("Start from") as HTMLSelectElement).value).toBe("")
    expect(rank().disabled).toBe(false)
    type(screen.getByLabelText("Learning rate"), "0.0002")
    await click(button(/Save and review/))
    await waitFor(() => expect(writes[0]?.body).toEqual({ config: { lr: 0.0002, init_from: null } }))
    expect(await screen.findByText("Starts from")).toBeDefined()
    expect(button("Start now").disabled).toBe(false)
    done({}, { state: "queued", mode: "now" })
    await click(button("Start now"))
    expect(writes.at(-1)!.path).toBe("/v1/train/jobs/a/start")
    await waitFor(() => expect(router.state.location.search).toBe(""))
    expect(await screen.findByRole("button", { name: "Remove from queue" })).toBeDefined()
  })
  it("shows what the server refuses, in the setup and in the chat", async () => {
    const why = "v1 was trained with rank 8: set rank to 8, or init_from to null to start from the base model"
    done()
    check = () => [{ errors: { init_from: "there is no version v1" }, error: { message: "m" } }, 400]
    open("/models/training/a")
    await click(await screen.findByRole("button", { name: "Go on from v2" }))
    expect(await screen.findByText("There is no version v1")).toBeDefined()
    expect(button(/Save and review/).disabled).toBe(true)
    refusal = { errors: { rank: why }, error: { message: `rank: ${why}` } }
    const args = JSON.stringify({ id: "a", config: { init_from: "v1" } }), started = JSON.stringify({ id: "a", action: "start" })
    const got = await runTool("set_training_config", args, { approve: async () => false }) as any
    expect(got.errors).toEqual([`rank: ${why}`])
    expect(toolLine("set_training_config", args, got).text).toContain("set rank to 8")
    const start = await runTool("control_training", started, { approve: async () => true }) as any
    expect(start.errors).toEqual([`rank: ${why}`])
  })
})

describe("Hugging Face token", () => {
  it("sends the typed token once and keeps none of it on screen", async () => {
    reads["/v1/engine/secrets"] = { "hf-token": { set: true, hint: "wxyz", checked: null, user_ok: null } }
    render(<TooltipProvider><Tokens /></TooltipProvider>)
    expect(await screen.findByText("Token set, ends in wxyz")).toBeDefined()
    const field = screen.getByLabelText("New token") as HTMLInputElement
    expect(field.type).toBe("password")
    type(field, "hf_secret_value")
    await click(button("Replace token"))
    expect(writes).toEqual([{ path: "/v1/engine/secrets", body: { "hf-token": "hf_secret_value" } }])
    await waitFor(() => expect(field.value).toBe(""))
    await click(button("Check token"))
    expect(writes.at(-1)).toEqual({ path: "/v1/engine/secrets/check", body: { name: "hf-token" } })
  })
  it("has one card a token, and says what is left at GitHub", async () => {
    reads["/v1/engine/secrets"] = { "hf-token": { set: false }, "github-token": { set: true, hint: "wxyz", checked: 1_800_000_000, user_ok: true, left: 4987, limit: 5000, reset: 1_800_000_000 } }
    render(<TooltipProvider><Tokens /></TooltipProvider>)
    expect((await screen.findByText(/GitHub accepted it/)).textContent).toContain("4,987 of 5,000 requests left until ")
    await click(button("Check token"))
    expect(writes.at(-1)).toEqual({ path: "/v1/engine/secrets/check", body: { name: "github-token" } })
  })
})

describe("chat tool", () => {
  it("changes a training job only after approval", async () => {
    reads["/v1/train/jobs/a"] = detail("a")
    const asked: string[] = [], details: (string[] | undefined)[] = []
    const run = (answer: boolean) => runTool("control_training", JSON.stringify({ id: "a", action: "queue" }), { approve: async (c) => { asked.push(c.what); details.push(c.details); return answer } })
    expect(await run(false)).toMatchObject({ declined: true })
    expect(writes).toHaveLength(0)
    expect(await run(true)).toMatchObject({ ok: true })
    expect(asked[0]).toBe("Training job a: Queue the job for tonight.")
    expect(writes[0].path).toBe("/v1/train/jobs/a/queue")
    expect(details[0]!.slice(0, 2)).toEqual(["Trains: Attention layers and recurrent (GDN) layers",
      "Settings: rank 16, alpha 32, learning rate 0.0001, 3 passes, batch 1,024 tokens × 4, examples up to 4,096 tokens"])
    expect(details[0]![2]).toContain("290 steps at 136 tokens a second")
  })
  it("reads the options, and sets only a job's settings, without a card", async () => {
    reads["/v1/train/defaults"] = DEFAULTS
    reads["/v1/train/jobs/a"] = detail("a")
    const no = { approve: async () => { throw new Error("no card is expected") } }
    const options = await runTool("get_training_options", "", no) as any
    expect([options.settings.length, options.settings[1].max, options.settings[0].choices.length, options.tokens_a_second]).toEqual([6, 64, 4, 135.5])
    // the second read is after the edit
    let read = 0
    const faked = globalThis.fetch, warnings = [{ key: "targets", message: "Test other languages too." }]
    globalThis.fetch = (async (path: string, init: RequestInit = {}) => path === "/v1/train/jobs/a" && read++
      ? json(detail("a", { config: { ...CONFIG, lr: 0.00005, early_stop: { ...CONFIG.early_stop, patience: 2 } }, plan: { ...PLAN, warnings } })) : faked(path, init)) as typeof fetch
    const args = { id: "a", config: { lr: 0.00005, "early_stop.patience": 2 } }
    const got = await runTool("set_training_config", JSON.stringify(args), no) as any
    expect(writes).toEqual([{ path: "/v1/train/jobs/a/edit", body: { config: args.config } }])
    expect(got).toMatchObject({ ok: true, old: { lr: 0.0001, "early_stop.patience": 5 }, new: args.config, warnings, estimate: { steps: 290, seconds: 7600 } })
    expect(toolLine("set_training_config", JSON.stringify(args), got).text).toBe("Set lr to 0.00005, early_stop.patience to 2 for training job a")
    const job = await runTool("read_training_job", JSON.stringify({ id: "a" }), no) as any
    expect(job.config.lr).toBe(0.00005)
  })
})

const LIST_SETTINGS = [
  { key: "size", group: "common", type: "choice", label: "How small", help: "Fewer is faster.", default: "balanced", choices: [{ value: "careful", label: "Careful", help: "384" }, { value: "balanced", label: "Balanced", help: "320" }] },
  { key: "tokens", group: "advanced", type: "int", min: 16000, max: 1000000, label: "Tokens measured", help: "How much.", default: 64000 },
]
const LIST_CONFIG = { size: "balanced", guard_share: 0.4, tokens: 64000, max_len: 4096, batch_tokens: 4096, seed: 42, base: null }
const row = (top1: number, kl: number) => ({ top1, kl, tokens: 9000 })
const FOUND = {
  counts: { 256: { own: row(0.95, 0.03), knowledge: row(0.79, 0.21) }, 320: { own: row(0.96, 0.02), knowledge: row(0.91, 0.07) }, 384: { own: row(0.98, 0.01), knowledge: row(0.95, 0.03) } },
  limits: { kl: 0.1, top1: 0.88 }, fits: { 384: true, 320: true, 256: false }, proposed: 320, why: "A list of 256 experts is outside the limits on knowledge.", halves: { own: 0.93 },
}
const listJob = (over: object = {}, data: object = {}) => {
  const d = detail("a", { kind: "experts", config: LIST_CONFIG, plan: null, prompts: [], ...over })
  return { ...d, data: { ...d.data, answers: { own: 0, done: 0, left: 200 }, ...data } }
}

describe("expert lists", () => {
  beforeEach(() => { reads = { "/v1/train": overview([]), "/v1/train/defaults": { ...DEFAULTS, list_settings: LIST_SETTINGS } }; check = () => [{ plan: null }] })
  it("is chosen as the kind of a new job", async () => {
    const router = open("/models/training/new")
    await click(await screen.findByRole("button", { name: "Expert list" }))
    expect(screen.getByText(/Nothing is deleted\. The model keeps all its experts/)).toBeDefined()
    expect(screen.queryByRole("button", { name: /Test set/ })).toBeNull()
    type(screen.getByLabelText("Name"), "code")
    type(screen.getByLabelText("What is it for?"), "Write Python.")
    reads["/v1/train/jobs/new-job"] = listJob({ id: "new-job", state: "draft" })
    await click(button(/Create and go on/))
    await waitFor(() => expect(router.state.location.pathname).toBe("/models/training/new-job"))
    expect(writes).toEqual([{ path: "/v1/train/jobs", body: { name: "code", about: "Write Python.", kind: "experts", data: { source: "none" }, config: {} } }])
  })
  it("is not offered by a server without expert modes", async () => {
    reads["/v1/train/defaults"] = { ...DEFAULTS, list_settings: [] }
    open("/models/training/new")
    await screen.findByLabelText("Name")
    expect(screen.queryByRole("button", { name: "Expert list" })).toBeNull()
  })
  it("has its own settings", async () => {
    reads["/v1/train/jobs/a"] = listJob()
    open("/models/training/a?step=settings")
    expect(await screen.findByLabelText("How small")).toBeDefined()
    expect(screen.queryByLabelText("Rank")).toBeNull()
    type(screen.getByLabelText("Tokens measured"), "90000")
    await click(button(/Save and review/))
    expect(writes).toEqual([{ path: "/v1/train/jobs/a/edit", body: { config: { tokens: 90000 } } }])
  })
  it("can only be queued for the night while the model has answers to write", async () => {
    reads["/v1/train/jobs/a"] = listJob()
    open("/models/training/a?step=review")
    expect(await screen.findByText(/The model writes up to 200 answers of its own first, at night only/)).toBeDefined()
    expect(screen.queryByRole("button", { name: "Start now" })).toBeNull()
    await click(button("Queue for tonight"))
    expect(writes).toEqual([{ path: "/v1/train/jobs/a/queue", body: {} }])
  })
  it("can start at once when all answers are there", async () => {
    reads["/v1/train/jobs/a"] = listJob({}, { answers: { own: 200, done: 0, left: 0 } })
    open("/models/training/a?step=review")
    expect(await screen.findByRole("button", { name: "Start now" })).toBeDefined()
  })
  it("shows the answers, the wait for the night, and the measuring", async () => {
    reads["/v1/train/jobs/a"] = listJob({ state: "queued", mode: "night", why: "waiting for the night window", progress: { answers: { done: 40, all: 200 } } }, { answers: { own: 0, done: 40, left: 160 } })
    open("/models/training/a")
    expect((await screen.findAllByText("waiting for the night window")).length).toBe(1)
    expect(screen.getByText("40 of up to 200 prompts answered")).toBeDefined()
    expect(screen.queryByRole("button", { name: "Start now" })).toBeNull()
    cleanup()
    reads["/v1/train/jobs/a"] = listJob({ state: "running", progress: { phase: "measuring", tokens: { done: 100, all: 400 }, eta_s: 600, tok_s: 900 } })
    open("/models/training/a")
    expect(await screen.findByText("Reading the texts, 25 % of the whole run")).toBeDefined()
    expect(screen.getByText(/^900 tok\/s, 10 min/).textContent).toEndWith("left")
  })
  it("uses the proposed list at once, and one that did not pass only after naming what suffers", async () => {
    reads["/v1/train/jobs/a"] = listJob({ state: "done", versions: [{ v: 1, found: FOUND, report: null }] })
    open("/models/training/a")
    expect(await screen.findByText("Proposed: 320 of 512 experts in each layer.")).toBeDefined()
    expect(within(screen.getByRole("row", { name: /^Close enough/ })).getAllByRole("cell").map((c) => c.textContent)).toEqual(["Yes", "Yes", "No"])
    await click(button("Use the list of 320"))
    await click(within(screen.getByRole("group", { name: "Experts in each layer" })).getByRole("button", { name: "256" }))
    await click(button("Use the list of 256"))
    const dialog = await screen.findByRole("dialog")
    expect(dialog.textContent).toContain("These would suffer: general knowledge.")
    expect(writes).toHaveLength(1)
    await click(within(dialog).getByRole("button", { name: "Use it all the same" }))
    expect(writes).toEqual([{ path: "/v1/train/jobs/a/versions/1/publish", body: { count: 320 } }, { path: "/v1/train/jobs/a/versions/1/publish", body: { count: 256, confirm: true } }])
  })
  it("leads to the aliases once it is in use, compares and removes it", async () => {
    const report = { judge: null, regression: [], samples: [], recommendation: "No judgement: compare the samples before you use it.", faults: [{ name: "Has no end", base: 0, adapter: 2, total: 33 }] }
    reads["/v1/train/jobs/a"] = listJob({ state: "done", list: { id: "code-list", v: 1, count: 320 }, versions: [{ v: 1, found: FOUND, report }] })
    open("/models/training/a")
    expect((await screen.findByRole("link", { name: "Choose it for an alias" })).getAttribute("href")).toBe("/models")
    expect(screen.queryByRole("button", { name: /Use the list of/ })).toBeNull()
    expect(screen.getByRole("row", { name: /Has no end/ }).textContent).toContain("2 of 33 (more)")
    await click(button("Try it beside the full model"))
    await click(button("Remove the list"))
    await click(within(await screen.findByRole("dialog")).getByRole("button", { name: "Remove the list" }))
    expect(writes.map((w) => w.path)).toEqual(["/v1/train/jobs/a/versions/1/compare", "/v1/train/jobs/a/versions/1/withdraw"])
  })
  it("says so when no size is close enough, and still shows the table", async () => {
    reads["/v1/train/jobs/a"] = listJob({ state: "done", versions: [{ v: 1, found: { ...FOUND, proposed: null, fits: { 384: false, 320: false, 256: false } }, report: null }] })
    open("/models/training/a")
    expect(await screen.findByText(/so none is proposed/)).toBeDefined()
    expect(screen.getByRole("table")).toBeDefined()
  })
  it("leaves the picture of the engine as it is", () => {
    const o = (kind: string) => overview([summary("a", { state: "running", kind })], { runner: { state: "training", job: "a", why: null } }) as unknown as Overview
    expect(showOf(o("experts"))).toBeNull()
    expect(showOf(o("lora"))).not.toBeNull()
  })
})
