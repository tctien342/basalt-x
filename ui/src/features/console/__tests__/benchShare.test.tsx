/**
 * Bench panel + Share card (plan Task 8): the fixed-order one-pass run with
 * Bearer auth and result save, cancel, the wait-idle/no-model gates, and the
 * card's DOM controls over a clean 1200x630 canvas (Run again on bench
 * results; the Copy failure note).
 */
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it } from "bun:test"

import { BENCH_ORDER, readBenchResult } from "@/features/console/bench"
import { BenchPanel } from "@/features/console/BenchPanel"
import { ShareCard } from "@/features/console/ShareCard"
import type { Rig } from "@/features/console/modelControls"

const rig = (over: Partial<Rig> = {}): Rig => ({
  model: "m",
  ready: true,
  busy: false,
  gpu: "RTX 4090",
  cpu: "Ryzen  /  32 GB RAM",
  build: "v1.2.3 · abc123",
  ...over,
})

const timingsResponse = new Response(
  JSON.stringify({
    timings: { predicted_n: 100, predicted_per_second: 50, prompt_n: 400, prompt_per_second: 200 },
    usage: { completion_tokens: 100, prompt_tokens: 400 },
  }),
  { status: 200, headers: { "Content-Type": "application/json" } },
)

beforeEach(() => {
  sessionStorage.clear()
  setSessionKeySafe("bench-key")
})
afterEach(() => {
  cleanup()
  sessionStorage.clear()
})

function setSessionKeySafe(key: string): void {
  sessionStorage.setItem("basalt.key", key)
}

describe("BenchPanel", () => {
  it("runs the four fixtures in the FIXED order, one pass, keyed", async () => {
    const bodies: { url: string; body: Record<string, unknown>; auth: string | null }[] = []
    globalThis.fetch = (async (input: string | URL | Request, init?: RequestInit) => {
      bodies.push({
        url: String(input),
        body: JSON.parse(String(init?.body)),
        auth: (init?.headers as Record<string, string>)?.Authorization ?? null,
      })
      return timingsResponse.clone()
    }) as unknown as typeof globalThis.fetch
    let result: unknown = null
    render(
      <BenchPanel
        rig={rig()}
        onClose={() => {}}
        onResult={(r) => {
          result = r
        }}
      />,
    )
    fireEvent.click(screen.getByRole("button", { name: "Run" }))
    await waitFor(() => expect(bodies).toHaveLength(4))
    expect(bodies.map((b) => b.url)).toEqual(["/v1/chat/completions", "/v1/chat/completions", "/v1/chat/completions", "/v1/chat/completions"])
    const prompts = bodies.map((b) => {
      const content = (b.body.messages as { content: string }[])[0].content
      return content
    })
    expect(prompts[0]).toMatch(/^Explain how a B-tree differs from an LSM tree/)
    expect(prompts[1]).toMatch(/^Output a JSON array of 200 objects/)
    expect(prompts[2]).toMatch(/^Write an essay on the Odyssey\.$/)
    expect(prompts[3]).toMatch(/^Document \d+:\n/)
    expect((bodies[1].body as { max_tokens: number }).max_tokens).toBe(8192) // struct's own budget
    expect(bodies.every((b) => b.auth === "Bearer bench-key")).toBe(true)
    expect(bodies.every((b) => (b.body.chat_template_kwargs as { enable_thinking: boolean }).enable_thinking === false)).toBe(true)

    await waitFor(() => expect(result).not.toBeNull())
    const rows = (result as { rows: Record<string, { tps: number }> }).rows
    expect(rows[BENCH_ORDER[0]].tps).toBe(50)
    expect(rows[BENCH_ORDER[3]].tps).toBe(200) // prefill reads the prompt rate
    expect(readBenchResult()?.rows.prose.tps).toBe(50) // the pass is saved for the card
    // The finished rows show their rates.
    await waitFor(() => expect(screen.getAllByText("50.0").length).toBe(3))
    expect(screen.getAllByText("200").length).toBeGreaterThan(0)
  })

  it("a busy server waits; no model disables the run", async () => {
    let calls = 0
    globalThis.fetch = (async () => {
      calls += 1
      return timingsResponse.clone()
    }) as unknown as typeof globalThis.fetch
    const { rerender } = render(<BenchPanel rig={rig({ busy: true })} onClose={() => {}} onResult={() => {}} />)
    fireEvent.click(screen.getByRole("button", { name: "Run" }))
    expect(screen.getByText("Wait for the server to be idle")).toBeDefined()
    expect(calls).toBe(0)

    rerender(<BenchPanel rig={rig({ ready: false })} onClose={() => {}} onResult={() => {}} />)
    expect((screen.getByRole("button", { name: "Run" }) as HTMLButtonElement).disabled).toBe(true)
  })

  it("no loaded model explains itself and keeps Run off", () => {
    globalThis.fetch = (async () => timingsResponse.clone()) as unknown as typeof globalThis.fetch
    render(<BenchPanel rig={rig({ ready: false })} onClose={() => {}} onResult={() => {}} />)
    expect(screen.getByText("No model is loaded. Pick one from the model menu.")).toBeDefined()
    expect((screen.getByRole("button", { name: "Run" }) as HTMLButtonElement).disabled).toBe(true)
  })

  it("cancel resets the pass and says so", async () => {
    let release!: () => void
    globalThis.fetch = (async () => {
      await new Promise<void>((res) => {
        release = res
      })
      return timingsResponse.clone()
    }) as unknown as typeof globalThis.fetch
    render(<BenchPanel rig={rig()} onClose={() => {}} onResult={() => {}} />)
    fireEvent.click(screen.getByRole("button", { name: "Run" }))
    await act(async () => {
      await Promise.resolve()
    })
    fireEvent.click(screen.getByRole("button", { name: "Cancel" }))
    expect(screen.getByText("Cancelled")).toBeDefined()
    expect(screen.queryByText("Measuring")).toBeNull()
    release()
  })
})

describe("ShareCard", () => {
  const best = {
    kind: "best" as const,
    model: "qwen4-35b",
    dec: 140,
    pre: 4297,
    gpu: "RTX 4090",
    cpu: "Ryzen  /  32 GB RAM",
    build: "v1.2.3 · abc123",
  }

  it("renders the 1200x630 canvas with DOM controls over it", () => {
    globalThis.fetch = (async () => new Response("<svg/>", { status: 200 })) as unknown as typeof globalThis.fetch
    const closed: number[] = []
    render(<ShareCard data={best} onClose={() => closed.push(1)} />)
    const canvas = document.querySelector("canvas") as HTMLCanvasElement
    expect(canvas.getAttribute("width")).toBe("1200")
    expect(canvas.getAttribute("height")).toBe("630")
    expect(screen.getByRole("button", { name: "Close" })).toBeDefined()
    expect(screen.getByRole("button", { name: /Copy image/ })).toBeDefined()
    expect(screen.getByRole("button", { name: /Switch style/ })).toBeDefined()
    expect(screen.getByRole("link", { name: /Download/ })).toBeDefined()
    expect(screen.queryByRole("button", { name: "Run again" })).toBeNull() // best cards do not re-run
    fireEvent.click(screen.getByRole("button", { name: "Close" }))
    expect(closed).toHaveLength(1)
  })

  it("bench results carry Run again; the card names the file", () => {
    globalThis.fetch = (async () => new Response("<svg/>", { status: 200 })) as unknown as typeof globalThis.fetch
    const again: number[] = []
    render(
      <ShareCard
        data={{
          kind: "bench",
          model: "qwen4-35b",
          gpu: "g",
          cpu: "c",
          build: "b",
          bench: {
            model: "qwen4-35b",
            gpu: "g",
            cpu: "c",
            build: "b",
            at: Date.now(),
            rows: {
              conv: { tps: 1, n: 2, est: false, acc: null, len: null },
              struct: { tps: 3, n: 4, est: false, acc: null, len: null },
              prose: { tps: 5, n: 6, est: false, acc: null, len: null },
              prefill: { tps: 7, n: 8, est: false },
            },
          },
        }}
        onClose={() => {}}
        onAgain={() => again.push(1)}
      />,
    )
    fireEvent.click(screen.getByRole("button", { name: "Run again" }))
    expect(again).toHaveLength(1)
  })

  it("a clipboard that cannot take images says so under the card", async () => {
    globalThis.fetch = (async () => new Response("<svg/>", { status: 200 })) as unknown as typeof globalThis.fetch
    Object.defineProperty(navigator, "clipboard", { value: undefined, configurable: true })
    render(<ShareCard data={best} onClose={() => {}} />)
    fireEvent.click(screen.getByRole("button", { name: /Copy image/ }))
    await waitFor(() =>
      expect(screen.getByText("Copying an image needs HTTPS or localhost here. Use Download.")).toBeDefined(),
    )
  })
})