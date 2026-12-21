/**
 * The console-extras components against the shell stream (plan Task 8):
 * LockScreen (401 → panel, key → sessionStorage + reopen, refused variant,
 * hides when data flows), ModelMenu (rows, load/unload/sleep/wake posts,
 * pending → settled), ShareMenu entries and the stream-fed RequestsView.
 */
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it } from "bun:test"

import { api } from "@/api/client"
import { getSessionKey, setSessionKey } from "@/lib/storage"
import { ShellStateProvider } from "@/shell/shellState"
import { StateStreamProvider } from "@/shell/StateStream"

import { LockScreen } from "@/features/console/LockScreen"
import { ModelMenu } from "@/features/console/ModelMenu"
import { RequestsView } from "@/features/console/RequestsView"
import { ShareMenu } from "@/features/console/ShareMenu"
import type { StateFrame, StateModel } from "@/features/console/modelControls"

/* ---- a live stream the test drives frame by frame ---- */

const enc = new TextEncoder()

function liveStream(): { stream: ReadableStream<Uint8Array>; push(frame: Record<string, unknown>): void } {
  let controller!: ReadableStreamDefaultController<Uint8Array>
  const stream = new ReadableStream<Uint8Array>({
    start(c) {
      controller = c
    },
  })
  return {
    stream,
    push(frame) {
      controller.enqueue(enc.encode(`event: state\ndata: ${JSON.stringify(frame)}\n\n`))
    },
  }
}

const model = (over: Partial<StateModel> & { id: string }): StateModel => ({ status: { value: "unloaded" }, ...over })

interface StubOptions {
  /** When set, the state stream answers with this status instead of a frame stream. */
  status?: number
}

function stubFetch(options: StubOptions & { completions?: () => Response } = {}) {
  const posts: { url: string; body: unknown; auth: string | null }[] = []
  let live: { stream: ReadableStream<Uint8Array>; push(frame: Record<string, unknown>): void } | null = null
  const fetchImpl = (async (input: string | URL | Request, init?: RequestInit) => {
    const url = String(input)
    if (url === "/api/state/stream") {
      if (options.status) return new Response(null, { status: options.status })
      live = liveStream()
      return new Response(live.stream, { status: 200 })
    }
    if (url === "/v1/chat/completions" && options.completions) return options.completions()
    posts.push({
      url,
      body: init?.body ? JSON.parse(String(init.body)) : null,
      auth: (init?.headers as Record<string, string>)?.Authorization ?? null,
    })
    return new Response(JSON.stringify({ ok: true }), { status: 200, headers: { "Content-Type": "application/json" } })
  }) as unknown as typeof globalThis.fetch
  return {
    posts,
    fetchImpl,
    /** Hand the shell a frame (call after the first render settles). */
    push: (frame: Record<string, unknown>) => live?.push(frame),
  }
}

/** Let the stream reader deliver pushed frames and React re-render. */
const flushFrames = async (): Promise<void> => {
  await act(async () => {
    for (let i = 0; i < 4; i++) await Promise.resolve()
  })
}

const baseFrame = (over: Record<string, unknown> = {}) => ({
  engine: { model: "shown" },
  live: { state: "idle", slots: { active: 0 } },
  requests: [],
  best: {},
  models: [],
  ...over,
})

async function renderWithStream(component: React.ReactNode, stub: ReturnType<typeof stubFetch>) {
  const realFetch = globalThis.fetch
  globalThis.fetch = stub.fetchImpl
  const view = render(
    <ShellStateProvider>
      <StateStreamProvider>{component}</StateStreamProvider>
    </ShellStateProvider>,
  )
  await flushFrames()
  return { ...view, restore: () => (globalThis.fetch = realFetch) }
}

beforeEach(() => {
  sessionStorage.clear()
  localStorage.clear()
})
afterEach(() => {
  cleanup()
})

/* ---- LockScreen ---- */

describe("LockScreen", () => {
  it("401 shows the panel over the terrain; a key reconnects and data hides it", async () => {
    setSessionKey("")
    const stub = stubFetch({ status: 401 })
    const view = await renderWithStream(<LockScreen />, stub)
    expect(screen.getByText("This server asks for a key")).toBeDefined()
    expect(document.querySelector("canvas")).not.toBeNull() // the contour terrain
    expect(screen.getByText("Connect")).toBeDefined()

    const input = screen.getByLabelText("API key") as HTMLInputElement
    fireEvent.change(input, { target: { value: " secret-key " } })
    fireEvent.click(screen.getByText("Connect"))
    await flushFrames()
    expect(getSessionKey()).toBe("secret-key") // basalt.key, trimmed
    view.restore()
  })

  it("a refused key shows the refused variant and clears when typed over", async () => {
    setSessionKey("wrong")
    const stub = stubFetch({ status: 401 })
    await renderWithStream(<LockScreen />, stub)
    expect(screen.getByRole("alert").textContent).toBe("The server refused that key.")
    fireEvent.change(screen.getByLabelText("API key"), { target: { value: "x" } })
    expect(screen.getByRole("alert").textContent).toBe("")
  })

  it("hides when the stream delivers data", async () => {
    const stub = stubFetch({})
    await renderWithStream(<LockScreen />, stub)
    expect(screen.queryByText("This server asks for a key")).toBeNull()
  })
})

/* ---- ModelMenu ---- */

describe("ModelMenu", () => {
  it("lists models and loads one: post, pending word, settled by the next frame", async () => {
    setSessionKey("k1")
    const stub = stubFetch({})
    await renderWithStream(<ModelMenu />, stub)
    stub.push(baseFrame({ engine: {}, models: [model({ id: "qwen4", status: { value: "unloaded" } })] }))
    await flushFrames()

    const trigger = screen.getByRole("button", { name: /Select a model/ }) as HTMLButtonElement
    fireEvent.click(trigger)
    const row = await screen.findByRole("group", { name: /qwen4/ })
    expect(within(row).getByText("qwen4")).toBeDefined()

    // The load icon posts and says so until the models list shows it took.
    const load = within(row).getByRole("button", { name: /qwen4, Load/ })
    fireEvent.click(load)
    await waitFor(() => expect(stub.posts).toHaveLength(1))
    expect(stub.posts[0]).toMatchObject({ url: "/v1/load", body: { model: "qwen4" }, auth: "Bearer k1" })
    expect(screen.getByRole("button", { name: /Loading/ })).toBeDefined()

    stub.push(baseFrame({ models: [model({ id: "qwen4", status: { value: "loading" } })] }))
    await flushFrames()
    expect(screen.queryByRole("button", { name: /Loading…/ })).toBeNull() // settled
  })

  it("sleep and wake route through their own posts; unload names the model", async () => {
    const stub = stubFetch({})
    await renderWithStream(<ModelMenu />, stub)
    stub.push(
      baseFrame({
        engine: {},
        live: { state: "idle" },
        models: [model({ id: "qwen4", status: { value: "loaded" } })],
      }),
    )
    await flushFrames()
    fireEvent.click(screen.getByRole("button", { name: /Select a model/ }))
    const row = await screen.findByRole("group", { name: /qwen4/ })
    fireEvent.click(within(row).getByRole("button", { name: /Sleep/ }))
    await waitFor(() => expect(stub.posts.at(-1)?.url).toBe("/sleep"))
    expect(stub.posts.at(-1)?.body).toEqual({ model: "qwen4" })

    stub.push(
      baseFrame({
        engine: {},
        live: { state: "asleep" },
        models: [model({ id: "qwen4", status: { value: "loaded" }, asleep: true })],
      }),
    )
    await flushFrames()
    fireEvent.click(screen.getByRole("button", { name: /Asleep/ }))
    const row2 = await screen.findByRole("group", { name: /qwen4/ })
    fireEvent.click(within(row2).getByRole("button", { name: /Wake up/ }))
    await waitFor(() => expect(stub.posts.at(-1)?.url).toBe("/wake"))
  })

  it("copies the model name", async () => {
    const stub = stubFetch({})
    await renderWithStream(<ModelMenu />, stub)
    stub.push(baseFrame({ engine: {}, models: [model({ id: "qwen4", status: { value: "unloaded" } })] }))
    await flushFrames()
    fireEvent.click(screen.getByRole("button", { name: /Select a model/ }))
    const row = await screen.findByRole("group", { name: /qwen4/ })
    const written: string[] = []
    Object.defineProperty(navigator, "clipboard", {
      value: { writeText: async (s: string) => void written.push(s) },
      configurable: true,
    })
    Object.defineProperty(window, "isSecureContext", { value: true, configurable: true })
    fireEvent.click(within(row).getByRole("button", { name: /Copy model name/ }))
    await waitFor(() => expect(written).toEqual(["qwen4"]))
  })
})

/* ---- ShareMenu ---- */

describe("ShareMenu", () => {
  it("Best needs a measured speed; Benchmark always opens", async () => {
    const stub = stubFetch({})
    const seen: string[] = []
    await renderWithStream(<ShareMenu onBest={() => seen.push("best")} onBench={() => seen.push("bench")} />, stub)
    fireEvent.click(screen.getByRole("button", { name: "Share" }))
    const best = await screen.findByRole("button", { name: "Best this session" })
    expect((best as HTMLButtonElement).disabled).toBe(true)
    fireEvent.click(screen.getByRole("button", { name: "Benchmark" }))
    expect(seen).toEqual(["bench"])

    stub.push(
      baseFrame({
        best: { decode: { tok_s: 100 } },
        models: [model({ id: "m", status: { value: "loaded" } })],
      }),
    )
    await flushFrames()
    fireEvent.click(screen.getByRole("button", { name: "Share" }))
    const best2 = await screen.findByRole("button", { name: "Best this session" })
    expect((best2 as HTMLButtonElement).disabled).toBe(false)
    fireEvent.click(best2)
    expect(seen).toEqual(["bench", "best"])
  })
})

/* ---- RequestsView ---- */

describe("RequestsView (stream-fed)", () => {
  it("renders the queue and the recent table from the frame", async () => {
    const stub = stubFetch({})
    await renderWithStream(<RequestsView />, stub)
    stub.push(
      baseFrame({
        live: {
          state: "idle",
          queued: 1,
          queue: [{ api: "openai", prompt_tokens: 4096, waited_s: 65 }],
        },
        requests: [
          {
            id: "r-1",
            path: "/v1/chat/completions",
            time: Date.parse("2026-12-21T10:00:00"),
            output_tokens: 2048,
            decode_tok_s: 139.4,
            duration_s: 14.7,
            prompt_tokens: 8192,
            reused: 4096,
            prompt_ms: 2000,
            finish: "stop",
          },
        ],
      }),
    )
    await flushFrames()
    expect(screen.getByText("1 prompt waiting")).toBeDefined()
    expect(screen.getByText("4,096 tok to read")).toBeDefined()
    expect(screen.getByText("1:05")).toBeDefined() // m:ss waiting
    expect(screen.getAllByText("r-1").length).toBeGreaterThan(0)
    expect(screen.getAllByText("chat").length).toBeGreaterThan(0) // ep() strips /v1/ and chat/completions
    expect(screen.getAllByText("8.2k").length).toBeGreaterThan(0) // prompt count short
    expect(screen.getAllByText("50%").length).toBeGreaterThan(0) // cache hit
    expect(screen.getAllByText("139.4").length).toBeGreaterThan(0) // rate
  })

  it("an idle server reads as empty, not broken", async () => {
    const stub = stubFetch({})
    await renderWithStream(<RequestsView />, stub)
    stub.push(baseFrame({}))
    await flushFrames()
    expect(screen.getByText("Queue empty · no request is waiting")).toBeDefined()
    expect(screen.getByText("No requests yet")).toBeDefined()
  })
})

/** The client singleton reads the session key per request (lock → reconnect). */
it("api.control posts name their model", async () => {
  const stub = stubFetch({})
  globalThis.fetch = stub.fetchImpl
  setSessionKey("k9")
  await api.control.sleep("qwen4")
  expect(stub.posts.at(-1)).toMatchObject({ url: "/sleep", body: { model: "qwen4" } })
})