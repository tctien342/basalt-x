/** The helper and its jobs against a fake fetch: what the page says, and what it sends. */
import { act, cleanup, fireEvent, render, screen, within } from "@testing-library/react"
import { createMemoryRouter, RouterProvider } from "react-router"
import { afterEach, beforeEach, describe, expect, it } from "bun:test"

import { TooltipProvider } from "@/components/ui/tooltip"
import { kept } from "@/lib/find"
import { runTool } from "@/features/chat/tools"
import { fieldsOf, specOf, wrongNumbers, type Endpoint, type HelperState } from "../helper"
import { HelperPanel, WhoDoes } from "../helper-panel"
import { optionsOf, pickOption } from "../../../test-select"

const FAR: Endpoint = { url: "http://192.168.1.20:8080/v1", model: "small", calls: 6, key: true, public: false, thinking: null, temperature: null, top_p: null, top_k: null, max_tokens: null, seconds: 600 }
const LOOKED = { url: FAR.url, models: [{ id: "claude-x", owner: "anthropic", refused: true }, { id: "small", owner: "llamacpp", refused: false }], slots: 8, calls: 6, public: false, switch: true }
const state = (over: Partial<HelperState> = {}): HelperState => ({
  helper: null, away: false, aliases: ["qwen", "qwen-uncen"], jobs: [
    { key: "notes-curator", label: "Notes: curator", does: "Checks each new note.", choice: null, default: "qwen-uncen", now: "qwen-uncen", trouble: null },
    { key: "notes-dream", label: "Notes: nightly dream", does: "Tidies the notes at night.", choice: null, default: "qwen", now: "qwen", trouble: null }], ...over })

let writes: { path: string; body: any }[] = [], now: HelperState | null = null, answers: Record<string, [unknown, number?]> = {}
const realFetch = globalThis.fetch
const json = (data: unknown, status = 200) => new Response(JSON.stringify(data), { status, headers: { "Content-Type": "application/json" } })
beforeEach(() => {
  writes = []; answers = {}; now = state(); kept.clear()
  globalThis.fetch = (async (path: string, init: RequestInit = {}) => {
    if (init.method !== "POST") return now && path === "/v1/helper" ? json(now) : json({ error: { message: "not found" } }, 404)
    writes.push({ path, body: JSON.parse(String(init.body)) })
    return json(...((answers[path] ?? [now]) as [unknown, number?]))
  }) as typeof fetch
})
afterEach(() => { cleanup(); globalThis.fetch = realFetch })
const open = (element = <HelperPanel />) => render(<TooltipProvider><RouterProvider router={createMemoryRouter([{ path: "/", element }])} /></TooltipProvider>)
const click = async (el: Element) => { await act(async () => { fireEvent.click(el) }) }
const change = async (label: string, value: string) => { await act(async () => { fireEvent.change(screen.getByLabelText(label), { target: { value } }) }) }
const button = (name: string) => screen.getByRole("button", { name }) as HTMLButtonElement

describe("the advisor", () => {
  it("has a server of its own, and only reviews", async () => {
    const reviews = { key: "train-advisor", label: "Training: advisor", does: "Reviews.", choice: "@advisor", default: "qwen", now: "@advisor", trouble: null }
    now = state({ helper: FAR, advisor: { ...FAR, model: "big", public: true, away: false } })
    now.jobs.push(reviews)
    open()
    const options = async (name: string) => (await optionsOf(screen.getByLabelText(`Who does ${name}`))).map((o) => o.text)
    await screen.findByText("Advisor: big at 192.168.1.20:8080")
    expect(await options("Training: advisor")).toContain("Advisor: big")
    expect(await options("Notes: curator")).not.toContain("Advisor: big")
    screen.getByText("Its address is public: the settings and a few rows of what it reviews leave your network.")
    await click(button("Change advisor"))
    await click(button("Save advisor"))
    expect(Object.keys(writes[0].body)).toEqual(["advisor"])
  })
})

describe("the helper", () => {
  it("is found, tried and saved; numbers left empty are the server's", async () => {
    open()
    await click(await screen.findByRole("button", { name: "Set up a helper" }))
    expect(button("Save helper").disabled).toBe(true)
    await change("Address", "http://192.168.1.20:8080")
    await change("Token, if it wants one", "sekret")
    answers["/v1/helper/look"] = [LOOKED]
    await click(button("Find its models"))
    const model = await screen.findByLabelText("Model") as HTMLSelectElement
    expect([model.value, (await optionsOf(model))[0].disabled, (screen.getByLabelText("Calls side by side") as HTMLInputElement).value]).toEqual(["small", true, "6"])
    await pickOption(screen.getByLabelText("Thinking"), "false"); await change("Top P", "0,9")
    answers["/v1/helper/try"] = [{ seconds: 1.4, tok_s: 80, thought: true, problem: "it thought although thinking is off" }]
    await click(button("Try it"))
    await screen.findByText("Not usable as it is: it thought although thinking is off. 1.4 s, 80 tokens a second.")
    await change("Top K", "x")
    expect(button("Save helper").disabled).toBe(true)
    await change("Top K", "")
    await click(button("Save helper"))
    const spec = { url: FAR.url, model: "small", thinking: false, calls: 6, temperature: null, top_p: 0.9, top_k: null, max_tokens: null, seconds: 600, key: "sekret" }
    expect(writes.map((w) => w.body)).toEqual([{ url: "http://192.168.1.20:8080", key: "sekret" }, spec, { helper: spec }])
  })
  it("keeps its token unless another is typed, and says why it is refused", async () => {
    now = state({ helper: FAR })
    open()
    await click(await screen.findByRole("button", { name: "Change helper" }))
    screen.getByText(/One is kept/)
    answers["/v1/helper"] = [{ errors: { model: "the endpoint has no such model" } }, 400]
    await click(button("Save helper"))
    await screen.findByText("the endpoint has no such model")
    expect("key" in writes[0].body.helper).toBe(false)
  })
  it("reads and checks its fields", () => {
    expect(wrongNumbers({ ...fieldsOf(FAR), calls: "", temperature: "3", top_k: "1.5" })).toEqual({ calls: "A whole number from 1 to 16", temperature: "A number from 0 to 2", top_k: "A whole number from 0 to 1000" })
    expect(specOf(fieldsOf({ ...FAR, thinking: true }))).toMatchObject({ thinking: true, calls: 6, top_p: null })
  })
})

describe("who does which job", () => {
  it("offers the helper only when there is one, and changes a job at once", async () => {
    open()
    const pick = await screen.findByLabelText("Who does Notes: curator") as HTMLSelectElement
    expect((await optionsOf(pick)).map((o) => o.text)).toEqual(["Default: qwen-uncen", "qwen", "qwen-uncen"])
    await pickOption(pick, "qwen")
    expect(writes[0].body).toEqual({ jobs: { "notes-curator": "qwen" } })
  })
  const job = (label: string, over: object = {}) => ({ key: label.toLowerCase().replace(/\W+/g, "-"), label, does: `Does ${label}.`, choice: null, default: "qwen", now: "qwen", trouble: null, ...over })
  it("says who does a job without a name of its own, what holds, and offers only who can", async () => {
    now = state({ helper: FAR, deciders: ["qwen"] })
    now.jobs = [job("Chat: Infinity", { default: null, now: null, plain: "the alias of the chat", outside: false, own: ["effort", "temperature", "max_tokens"] }),
      job("Web pages: check", { default: "built-in", now: "built-in", outside: false, quick: true, own: [] }), job("Training: judge", { outside: false, own: ["temperature"] })]
    open()
    const options = async (name: string) => (await optionsOf(await screen.findByLabelText(`Who does ${name}`))).map((o) => o.text)
    expect(await options("Chat: Infinity")).toEqual(["Default: the alias of the chat", "qwen", "qwen-uncen"])
    expect(await options("Web pages: check")).toEqual(["Default: built-in", "qwen"])
    for (const said of [/never thinks and keeps it short/, /adapters and experts, nothing else/, /Always with a low temperature/]) screen.getByText(said)
    expect(screen.queryByLabelText("Search the jobs")).toBeNull()
  })
  it("can be searched when there are many, and a page's link leads to its own", async () => {
    now = state()
    now.jobs = ["Notes: curator", "Notes: nightly dream", ...Array.from({ length: 8 }, (_, i) => `Training: part ${i}`)].map((l) => job(l))
    const page = <><WhoDoes jobs={["notes-curator"]} /><HelperPanel /></>
    open(page)
    await screen.findByLabelText("Who does Notes: curator")
    expect(screen.getAllByRole("region").map((r) => r.getAttribute("aria-label")).filter((n) => ["Notes", "Training"].includes(n!))).toEqual(["Notes", "Training"])
    await act(async () => { fireEvent.change(screen.getByLabelText("Search the jobs"), { target: { value: "part 3" } }) })
    expect([screen.queryByLabelText("Who does Notes: curator"), screen.getByText("1 of 10").textContent]).toEqual([null, "1 of 10"])
    await act(async () => { fireEvent.click(screen.getByRole("link", { name: "Change it on the Engine page" })) })
    cleanup(); open()
    await screen.findByLabelText("Who does Notes: curator")
    expect((screen.getByLabelText("Search the jobs") as HTMLInputElement).value).toBe("Notes")
    expect(screen.queryByLabelText("Who does Training: part 3")).toBeNull()
  })
  it("says that the helper is away, why, and that the address is public", async () => {
    now = state({ helper: { ...FAR, public: true }, away: true })
    // not on the minute: the panel's clock moves in steps of 10 s
    now.jobs[0] = { ...now.jobs[0], choice: "@helper", trouble: { at: Date.now() / 1000 - 135, why: "it does not answer" } }
    open()
    await screen.findByText("It did not answer. This engine does its jobs until it is back.")
    screen.getByText(/address is public: the notes and documents/)
    within(screen.getByRole("region", { name: "Notes" })).getByText("qwen-uncen did it 2 min ago: it does not answer")
  })
  it("is named on the pages of the jobs, and not by an older server", async () => {
    now = state({ helper: FAR })
    now.jobs[1] = { ...now.jobs[1], choice: "@helper", now: "@helper" }
    open(<WhoDoes jobs={["notes-dream"]} />)
    await screen.findByText(/Nightly dream: small at 192.168.1.20:8080\./)
  })
  it("is changed from the chat only after approval", async () => {
    const cards: string[] = [], ask = (args: object, yes = true) => runTool("set_job_model", JSON.stringify(args), { approve: async (c) => { cards.push(c.what, ...(c.details ?? [])); return yes } }) as Promise<any>
    expect((await ask({ job: "judge", by: "default" })).jobs).toEqual(["notes-curator", "notes-dream"])
    expect((await ask({ job: "notes-dream", by: "helper" })).error).toContain("no helper is set up")
    now = state({ helper: FAR })
    await ask({ job: "notes-dream", by: "helper" }, false)
    expect([writes.length, cards]).toEqual([0, ["Let small at 192.168.1.20:8080 do this job: Notes: nightly dream.", "Tidies the notes at night.", "What it works on is sent to 192.168.1.20:8080", "While it is away the default does it"]])
    expect(await ask({ job: "notes-dream", by: "helper" })).toMatchObject({ ok: true })
    expect(writes[0].body).toEqual({ jobs: { "notes-dream": "@helper" } })
    now.jobs = [job("Web pages: check", { key: "web-check", quick: true, outside: false }), job("Training: judge", { key: "train-judge", outside: false })]
    expect((await ask({ job: "web-check", by: "qwen" })).error).toContain("chosen by the user")      // it does not pick who checks it
    expect((await ask({ job: "train-judge", by: "helper" })).error).toContain("cannot do this job")
    expect(writes.length).toBe(1)
  })
})
