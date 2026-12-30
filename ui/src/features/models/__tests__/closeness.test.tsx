import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, beforeEach, expect, mock, test } from "bun:test"

import { api } from "@/api/client"
import { Closeness, speedOf, type CheckState, type PathResult, type Result } from "../Closeness"

const m = (mean: number) => ({ mean, se: 0.001 })
const figures = { texts: 12, kld: m(0.007), noise: m(0.0024), same: m(0.966), noise_same: m(0.984), nll: m(0.012), noise_nll: m(0) }
const path = (over: Partial<PathResult> = {}): PathResult => ({ ...figures, kinds: { vi: figures, code: figures, en: figures }, covered: 0.97, worst: 0.31, tokens: 240, copies: { used: 900, read_used: 0 }, verdict: "small", why: null, ...over })
const result = (over: Partial<Result> = {}, both: Partial<PathResult> = {}): Result => ({ paths: { writing: path(both), alias: path(both) }, asked: { missed_q2: "all" }, settings: { missed_q2: "all", expert_mode: "full" }, at: Date.now() / 1000 - 60, seconds: 58, upper: false, outdated: false, ...over })
const state = (over: Partial<CheckState> = {}): CheckState => ({ available: true, running: null, failed: null, results: {}, ...over })
const server = { now: state(), start: mock(async (_: string, __: unknown): Promise<unknown> => ({})), cancel: mock(async (): Promise<unknown> => ({})) }
const real = { ...api.aliasCheck }

beforeEach(() => {
  server.start.mockClear(); server.cancel.mockClear()
  Object.assign(api.aliasCheck, { state: async () => server.now, start: server.start, cancel: server.cancel })
})
afterEach(() => { cleanup(); Object.assign(api.aliasCheck, real) })

// first: the poll keeps what it has once read
test("nothing on an older server", async () => {
  Object.assign(api.aliasCheck, { state: async () => { throw new Error("not found") } })
  const { container } = render(<Closeness name="fast" defaults={{}} />)
  await new Promise((r) => setTimeout(r, 30))
  expect(container.textContent).toBe("")
})

test("only the speed settings are asked for", () => {
  expect(speedOf({ temperature: 0.6, missed_q2: "all", thinking_template: "x", adaptive_k: 12 })).toEqual({ adaptive_k: 12, missed_q2: "all" })
})

test("tests the form's settings, shows how far it is and can be cancelled", async () => {
  server.now = state()
  const { unmount } = render(<Closeness name="fast" defaults={{ temperature: 0.6, missed_q2: "all" }} />)
  fireEvent.click(await screen.findByRole("button", { name: "Full test" }))
  expect(server.start).toHaveBeenCalledWith("fast", { missed_q2: "all" })
  unmount()
  server.now = state({ running: { alias: "fast", pass: "alias", done: 384, of: 1536, held: false } })
  render(<Closeness name="fast" defaults={{ missed_q2: "all" }} />)
  expect((await screen.findByRole("progressbar")).getAttribute("aria-valuenow")).toBe("25")
  fireEvent.click(screen.getByRole("button", { name: "Cancel" }))
  expect(server.cancel).toHaveBeenCalled()
})

test("the noise stands beside the result, which is out of date once a setting changes", async () => {
  server.now = state({ results: { fast: result() } })
  const { rerender } = render(<Closeness name="fast" defaults={{ missed_q2: "all" }} />)
  expect((await screen.findAllByText("Small")).length).toBe(3)
  expect(screen.getByRole("row", { name: /Multilingual/ }).textContent).toContain("0.0070 ± 0.00100.002496.6%98.4%+0.012")
  expect(screen.getByRole("row", { name: /Reading alone/ }).textContent).toContain("As the full model")
  expect(screen.getByText(/worst single token it is 0\.31/)).toBeTruthy()
  expect(screen.queryByText("Out of date")).toBeNull()
  rerender(<Closeness name="fast" defaults={{ missed_q2: "all", adaptive_k: 12 }} />)
  expect(screen.getByText("Out of date")).toBeTruthy()
})

test("no verdict without proof, and a refusal is said", async () => {
  server.now = state({ results: { fast: result({}, { verdict: null, why: "no 2-bit copy was used while writing, so this is not what the setting does" }) } })
  server.start.mockImplementationOnce(async () => { throw new Error("the engine is not loaded; send a message first") })
  render(<Closeness name="fast" defaults={{ missed_q2: "all" }} />)
  expect((await screen.findAllByText("No verdict")).length).toBe(3)
  expect(screen.getByText(/^No 2-bit copy was used/)).toBeTruthy()
  fireEvent.click(screen.getByRole("button", { name: "Full test" }))
  await waitFor(() => expect(screen.getByRole("alert").textContent).toContain("not loaded"))
})

test("a quick test shows both together alone and says what it stands on", async () => {
  server.now = state({ results: { fast: result({ quick: true, original_at: Date.now() / 1000 - 7500, paths: { alias: path({ tokens: 120 }) } }) } })
  render(<Closeness name="fast" defaults={{ missed_q2: "all" }} />)
  fireEvent.click(await screen.findByRole("button", { name: "Quick test" }))
  expect(server.start).toHaveBeenCalledWith("fast", { missed_q2: "all" }, true)
  await waitFor(() => expect(document.body.textContent).toContain("120 tokens of 12 texts"))
  expect(screen.queryByText("Reading alone")).toBeNull()
  expect(screen.queryByText(/nothing is switched on here/)).toBeNull()
  expect(document.body.textContent).toContain("against itself, measured 2")
})

const examples = { changed: 7, tokens: 120, shown: [{ kind: "vi", before: "bầu trời có màu", original: { text: " xanh", p: 0.61 }, path: { text: " đỏ", p: null }, kld: 0.2, again: true }] }
test("the places where the next word changes are shown while it runs and after", async () => {
  server.now = state({ running: { alias: "fast", pass: "alias", done: 60, of: 120, held: false, examples } })
  const { unmount } = render(<Closeness name="fast" defaults={{ missed_q2: "all" }} />)
  await waitFor(() => expect(document.body.textContent).toContain("7 of 120 places so far, the 1 furthest apart"))
  unmount()
  server.now = state({ results: { fast: result({}, { examples }) } })
  render(<Closeness name="fast" defaults={{ missed_q2: "all" }} />)
  await waitFor(() => expect(document.body.textContent).toContain("bầu trời có màu"))
  expect(document.body.textContent).toContain("61.0%")
  expect(document.body.textContent).toContain("chose another word here the second time")
})

test("a prompt goes to the full model, then to the form's settings, and the differences are marked", async () => {
  server.now = state()
  const sent: any[] = [], stream = api.chat.stream
  api.chat.stream = (async (body: any) => {
    sent.push(body)
    return { async *read() {
      yield { data: JSON.stringify({ choices: [{ delta: { content: sent.length === 1 ? "return one" : "return two" } }] }) }
      yield { data: JSON.stringify({ choices: [], usage: { completion_tokens: 100 }, timings: { predicted_per_second: 80 } }) }
    } }
  }) as any
  try {
    render(<Closeness name="fast" defaults={{ missed_q2: "all", temperature: 0.6 }} />)
    const box = await screen.findByLabelText("Prompt for both")
    fireEvent.click(screen.getByRole("button", { name: "100" }))
    fireEvent.change(box, { target: { value: "a function" } })
    fireEvent.keyDown(box, { key: "Enter" })
    await waitFor(() => expect(document.querySelectorAll("mark").length).toBe(2))
    expect([...document.querySelectorAll("mark")].map((m) => m.textContent)).toEqual(["one", "two"])
    expect(sent.map((b) => [b.model, b.missed_q2, b.expert_mode, b.max_tokens, b.temperature, b.tool_choice])).toEqual([["fast", "off", "full", 100, 0, "none"], ["fast", "all", "full", 100, 0, "none"]])
    expect(sent[1]).not.toHaveProperty("quality_mode")
    expect(document.body.textContent).toContain("100 tokens, cut at the limit, 80 tok/s")
  } finally { api.chat.stream = stream }
})
