/** The settings of the file storage against a server made up from the contract. */
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react"
import { MemoryRouter } from "react-router"
import { afterEach, beforeEach, expect, test } from "bun:test"

import { TooltipProvider } from "@/components/ui/tooltip"
import { pickOption } from "@/test-select"
import { FileStorage } from "../storage-panel"

const real = globalThis.fetch
let storage: any, sent: any[]
beforeEach(() => {
  storage = null; sent = []
  globalThis.fetch = (async (path: string, init: RequestInit = {}) => {
    const say = (b: unknown, status = 200) => new Response(JSON.stringify(b), { status })
    if (path.startsWith("/v1/tools/env")) return say({ entries: ["S3_KEY", "S3_SECRET"].map((name) => ({ name, hidden: true, about: "", updated: 1, used_by: [] })), limits: { entries: 64, value: 1, about: 1, hidden_min: 8 } })
    const limits = { days: 7, bytes: 1 }
    if ((init.method ?? "GET") === "GET") return say({ storage, limits })
    const body = JSON.parse(String(init.body)); sent.push({ path, body })
    if (body.bucket === "Bad") return say({ error: { message: "x" }, errors: { bucket: "small letters" } }, 400)
    if (body.bucket === "nope") return say({ error: { message: "the storage answered 404: NoSuchBucket" } }, 502)
    storage = body.endpoint === null ? null : { ...(storage ?? {}), ...body, tested: 1, missing: [] }
    return say({ storage, limits, tried: { link: false, why: "nas.example does not answer", deleted: true, listed: body.days === 0 } })
  }) as typeof fetch
})
afterEach(() => { cleanup(); globalThis.fetch = real })
const type = (label: string, value: string) => fireEvent.change(screen.getByLabelText(label), { target: { value } })
const click = async (name: string) => { const el = await screen.findByRole("button", { name }); await act(async () => { fireEvent.click(el) }) }

test("it is tried, refused at its field, kept, and says when the users' address does not work from here", async () => {
  render(<MemoryRouter><TooltipProvider><FileStorage /></TooltipProvider></MemoryRouter>)
  await screen.findByText("No file storage set")
  type("Address", "http://192.168.1.10:9000"); type("Bucket", "Bad")
  await pickOption(screen.getByLabelText("Access key"), "S3_KEY"); await pickOption(screen.getByLabelText("Secret key"), "S3_SECRET")
  await click("Test and save"); await screen.findByText("small letters")
  type("Bucket", "nope"); await click("Test and save"); await screen.findByText(/NoSuchBucket/)
  type("Bucket", "files"); await click("Test and save")
  await screen.findByText(/could not open its link \(nas.example does not answer\)/)
  await screen.findByText(/^Set: files/)
  expect(sent.at(-1).body).toEqual({ endpoint: "http://192.168.1.10:9000", public: "", bucket: "files", region: "us-east-1", prefix: "", days: 7, access: "S3_KEY", secret: "S3_SECRET" })
  expect(screen.queryByLabelText("Bucket policy")).toBeNull()
  type("Links work for (days)", "0")
  expect(screen.getByLabelText("Bucket policy").textContent).toContain("arn:aws:s3:::files/*")
  await click("Test and save"); await screen.findByText(/Anybody can list this bucket/)
  expect(sent.at(-1).body.days).toBe(0)
})
