/**
 * TestCard: the served-alias selector (with the protected tag), generated
 * test prompts, the streamed reply (md view + collapsed reasoning), the
 * optional base comparison and the empty-reply error.
 */
import { afterEach, beforeEach, describe, expect, it } from "bun:test"
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"

import type { AliasRow } from "../domain"
import { TestCard } from "../TestCard"

/* ---- fetch mock ---- */

interface Captured {
  method: string
  url: string
  body: unknown
}

function installFetch(respond: (method: string, url: string, body: unknown) => { status?: number; body?: unknown } | Response): Captured[] {
  const calls: Captured[] = []
  globalThis.fetch = (async (input: string | URL | Request, init?: RequestInit) => {
    const url = String(input)
    const method = init?.method ?? "GET"
    const body = init?.body != null ? JSON.parse(String(init.body)) : undefined
    calls.push({ method, url, body })
    const out = respond(method, url, body)
    if (out instanceof Response) return out
    return new Response(JSON.stringify(out.body ?? {}), { status: out.status ?? 200, headers: { "content-type": "application/json" } })
  }) as typeof fetch
  return calls
}

const sse = (deltas: { delta?: { content?: string; reasoning_content?: string } }[]): Response =>
  new Response(
    new ReadableStream({
      start(controller) {
        const enc = new TextEncoder()
        for (const d of deltas) controller.enqueue(enc.encode(`data: ${JSON.stringify({ choices: [d] })}\n\n`))
        controller.enqueue(enc.encode("data: [DONE]\n\n"))
        controller.close()
      },
    }),
    { status: 200, headers: { "content-type": "text/event-stream" } },
  )

const rows: AliasRow[] = [
  { name: "base", status: "live", served: true, hidden: false, adapters: [] },
  { name: "mix", status: "live", served: true, hidden: false, adapters: ["a"] },
  { name: "testing-one", status: "testing", served: true, hidden: true, adapters: ["a"] },
  { name: "gone", status: "removed", served: false, adapters: [] },
  { name: "prot", status: "live", served: true, protected: "the model's base alias", adapters: [] },
]

beforeEach(() => cleanup())
afterEach(() => cleanup())

describe("TestCard", () => {
  it("offers the served aliases (testing included, removed out) and picks the first unprotected", async () => {
    installFetch(() => ({ body: {} }))
    render(<TestCard rows={rows} base="base" />)
    const select = (await screen.findByLabelText("Alias")) as HTMLSelectElement
    await waitFor(() => expect(select.value).toBe("base"))
    expect(within(select).getAllByRole("option").map((o) => o.textContent)).toEqual(["base", "mix", "testing-one", "prot (protected)"])
  })

  it("fills prompts from the base and runs one through the stream", async () => {
    const calls = installFetch((method, url) => {
      if (method === "POST" && url === "/v1/lora/aliases/test-prompts") return { body: { prompts: ["P one", "P two"], base: "base" } }
      if (method === "POST" && url === "/v1/chat/completions") return sse([{ delta: { reasoning_content: "think " } }, { delta: { content: "Hello " } }, { delta: { content: "**world**" } }])
      return { body: {} }
    })
    render(<TestCard rows={rows} base="base" />)
    const select = (await screen.findByLabelText("Alias")) as HTMLSelectElement
    await waitFor(() => expect(select.value).toBe("base"))

    fireEvent.click(screen.getByRole("button", { name: "Generate test prompts from base" }))
    expect(await screen.findByText("2 test prompts ready from base")).toBeTruthy()
    expect(screen.getByRole("button", { name: "P one" })).toBeTruthy()

    fireEvent.click(screen.getByRole("button", { name: "P one" }))
    await waitFor(() => expect(calls.filter((c) => c.url === "/v1/chat/completions").length).toBe(1))
    const body = calls.find((c) => c.url === "/v1/chat/completions")!.body as Record<string, unknown>
    expect(body).toMatchObject({ model: "base", temperature: 0.7, max_tokens: 1024, reasoning_effort: "none" })
    expect(body.messages).toEqual([{ role: "user", content: "P one" }])

    // the reply renders through md: bold becomes <strong>, reasoning collapses
    const summary = await screen.findByText("Reasoning")
    expect(summary.closest("details")).toBeTruthy()
    const strong = await waitFor(() => document.querySelector(".md strong"))
    expect(strong?.textContent).toBe("world")
    expect(screen.getByText("Done")).toBeTruthy()
  })

  it("compares with the base: two streams, two columns", async () => {
    const calls = installFetch((_m, url) => (url === "/v1/chat/completions" ? sse([{ delta: { content: "ok" } }]) : { body: {} }))
    render(<TestCard rows={rows} base="base" />)
    const select = (await screen.findByLabelText("Alias")) as HTMLSelectElement
    await waitFor(() => expect(select.value).toBe("base"))
    fireEvent.change(select, { target: { value: "mix" } })
    fireEvent.click(screen.getByRole("checkbox", { name: /Compare with base/ }))
    const input = screen.getByLabelText("Prompt to test the alias")
    fireEvent.change(input, { target: { value: "hi" } })
    fireEvent.click(screen.getByRole("button", { name: "Send" }))
    await waitFor(() => expect(calls.filter((c) => c.url === "/v1/chat/completions").length).toBe(2))
    const models = calls.filter((c) => c.url === "/v1/chat/completions").map((c) => (c.body as { model: string }).model)
    expect(models).toEqual(["mix", "base"])
    expect(screen.getByText("Alias · mix")).toBeTruthy()
    expect(screen.getByText("Base · base")).toBeTruthy()
  })

  it("an empty reply is an error", async () => {
    installFetch((_m, url) => (url === "/v1/chat/completions" ? sse([]) : { body: {} }))
    render(<TestCard rows={rows} base="base" />)
    await waitFor(() => expect((screen.getByLabelText("Alias") as HTMLSelectElement).value).toBe("base"))
    fireEvent.change(screen.getByLabelText("Prompt to test the alias"), { target: { value: "hi" } })
    fireEvent.click(screen.getByRole("button", { name: "Send" }))
    expect(await screen.findByText("Empty reply")).toBeTruthy()
  })
})
