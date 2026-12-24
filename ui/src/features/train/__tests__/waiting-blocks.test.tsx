/** Changes to a job's blocks that wait for the owner: told on the job's page in every state, and used from there. */
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { createMemoryRouter, RouterProvider } from "react-router"
import { afterEach, beforeEach, expect, test } from "bun:test"

import { TooltipProvider } from "@/components/ui/tooltip"
import ModelsPage from "@/features/models"
import { detail, overview, summary } from "./fixtures"

const range = { min: 0, max: 9, default: 1 }, block = (id: string, name: string) => ({ id, name, text: `def prepare(row): return row  # ${id}`, workers: 8 })
const b1 = block("b1", "Clean"), b2 = block("b2", "Fix lengths")
const DRAFT = { version: 5, blocks: [b1, b2], sha: "new", by: "agent", at: 1, last: null as object | null, before: { blocks: [b1] } as object | null, kept: null, problem: null, workers: range, batch: range, asks: { row: range, run: range } }
let job: ReturnType<typeof detail>, draft: typeof DRAFT, posts: string[], refuse = ""
const realFetch = globalThis.fetch
const json = (data: unknown, status = 200) => new Response(JSON.stringify(data), { status, headers: { "Content-Type": "application/json" } })
const at = (state: string) => { job = detail("a", { state, data: { ...detail("a").data, source: "mix", script: { blocks: [b1], sha: "old" } } }) }

beforeEach(() => {
  draft = { ...DRAFT }; posts = []; refuse = ""; at("queued")
  globalThis.fetch = (async (path: string, init: RequestInit = {}) => {
    if (init.method === "POST") {
      posts.push(path)
      if (refuse && path.endsWith(refuse)) return json({ error: { message: "the disk is full" } }, 500)
      if (path === "/v1/scripts") return json(draft = { ...draft, version: 6, blocks: JSON.parse(String(init.body)).blocks, before: null })
      if (path === "/v1/scripts/try") return json(draft = { ...draft, last: { sha: "new", at: 2, error: null, rows: [], blocks: [] } })
      if (path.endsWith("/unqueue")) at("ready")
      if (path.endsWith("/data")) at("preparing")
      if (path.endsWith("/queue")) at("queued")
      return json({})
    }
    if (path === "/v1/train") return json(overview([summary("a", { state: job.state })]))
    if (path === "/v1/train/jobs/a") return json(job)
    if (path.startsWith("/v1/scripts/ready")) return json({ blocks: [], flows: [] })
    if (path.startsWith("/v1/scripts")) return json({ ...draft, rows: [] })
    return json({ error: { message: "not found" } }, 404)
  }) as typeof fetch
})
afterEach(() => { cleanup(); globalThis.fetch = realFetch })

function open() {
  const router = createMemoryRouter([{ path: "/models/:section?/:name?", element: <ModelsPage /> }], { initialEntries: ["/models/training/a"] })
  render(<TooltipProvider><RouterProvider router={router} /></TooltipProvider>)
  return router
}
const click = async (name: string) => { await act(async () => { fireEvent.click(await screen.findByRole("button", { name })) }) }
const notice = () => screen.findByRole("region", { name: "Changes to the blocks" })

test("a queued job tells of the change, and takes, tries and uses it from its own page", async () => {
  const router = open(), box = within(await notice())
  expect(box.getByText("The assistant made 1 change to the blocks. It waits for your OK")).toBeDefined()
  expect(box.getByText("Fix lengths")).toBeDefined()
  await click("Look at the change")
  await click("Accept")
  await click("Try on 20 rows")
  expect(posts).toEqual(["/v1/scripts", "/v1/scripts/try"])                  // the job still waits in the queue
  await click("Use and prepare")
  await waitFor(() => expect(router.state.location.search).toBe("?step=review&back=queue"))
  expect(posts.slice(2)).toEqual(["/v1/train/jobs/a/unqueue", "/v1/train/jobs/a/data"])
  expect(await screen.findByText(/Then put the job back in the queue here/)).toBeDefined()
})
test("a job whose data cannot be prepared goes back into the queue", async () => {
  draft = { ...DRAFT, before: null, last: { sha: "new", at: 2, error: null, rows: [], blocks: [] } }; refuse = "/data"
  open()
  expect(within(await notice()).getByText("Your block changes are not in the data yet")).toBeDefined()
  await click("Try and use them")
  await click("Use and prepare")
  await waitFor(() => expect(posts).toEqual(["/v1/train/jobs/a/unqueue", "/v1/train/jobs/a/data", "/v1/train/jobs/a/queue"]))
})
test("a run that goes on is left alone, and blocks in use are no news", async () => {
  at("running")
  open()
  const box = within(await notice())
  expect(box.getByText(/This run goes on with the data it has/)).toBeDefined()
  expect(box.queryByRole("button")).toBeNull()
  cleanup(); at("queued"); draft = { ...DRAFT, before: null, sha: "old" }
  open()
  await screen.findByText("Remove from queue")
  await act(async () => { await new Promise((r) => setTimeout(r, 50)) })
  expect(screen.queryByRole("region", { name: "Changes to the blocks" })).toBeNull()
})
