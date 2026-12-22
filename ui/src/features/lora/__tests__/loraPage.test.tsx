/**
 * LoraPage against a mocked fetch: the Served/All switch + count, the table's
 * action gating, the update ConfirmDialog (hidden-alias text, old stays),
 * load/unload/check/add POSTs, the operation strip, the engine-down and
 * no-library statuses, and the 5 s / 1 s-during-an-op cadence.
 */
import { afterEach, beforeEach, describe, expect, it, jest } from "bun:test"
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"

import LoraPage from "../LoraPage"
import type { LoraAdapter } from "../domain"

/* ---- fetch mock ---- */

interface Captured {
  method: string
  url: string
  body: unknown
}

type Responder = (method: string, url: string, body: unknown) => { status?: number; body?: unknown } | Response

function installFetch(respond: Responder): Captured[] {
  const calls: Captured[] = []
  globalThis.fetch = (async (input: string | URL | Request, init?: RequestInit) => {
    const url = String(input)
    const method = init?.method ?? "GET"
    const body = init?.body != null ? JSON.parse(String(init.body)) : undefined
    calls.push({ method, url, body })
    const out = respond(method, url, body)
    return out instanceof Response
      ? out
      : new Response(JSON.stringify(out.body ?? {}), { status: out.status ?? 200, headers: { "content-type": "application/json" } })
  }) as typeof fetch
  return calls
}

const ad = (o: Partial<LoraAdapter> = {}): LoraAdapter => ({
  id: "x",
  status: "live",
  kind: "lora",
  engine: { state: "loaded", pinned: false, vram_bytes: 2097152, idle_s: 3 },
  update: { available: true, latest: "f".repeat(40) },
  aliases: ["al"],
  source: { repo: "o/r", subfolder: "" },
  revision: "a".repeat(40),
  ...o,
})

const listBody = (adapters: LoraAdapter[], extra: Record<string, unknown> = {}) => ({
  adapters,
  operation: null,
  engine_up: true,
  checked_at: null,
  ...extra,
})

const postsTo = (calls: Captured[], url: string) => calls.filter((c) => c.method === "POST" && c.url === url)

beforeEach(() => {
  cleanup()
})

afterEach(() => {
  cleanup()
  jest.useRealTimers()
})

describe("LoraPage — table and switch", () => {
  it("served shows live+testing, All shows everything, with the count", async () => {
    installFetch(() => ({ body: listBody([ad({ id: "a", status: "live" }), ad({ id: "b", status: "testing" }), ad({ id: "c", status: "planned" }), ad({ id: "d", status: "removed" })]) }))
    render(<LoraPage />)
    await waitFor(() => expect(screen.getByText("2 / 4")).toBeTruthy())
    expect(screen.getByText("a")).toBeTruthy()
    expect(screen.getByText("b")).toBeTruthy()
    expect(screen.queryByText("planned")).toBeNull()

    fireEvent.click(screen.getByRole("button", { name: "All" }))
    await waitFor(() => expect(screen.getByText("4 / 4")).toBeTruthy())
    expect(screen.getByText("planned")).toBeTruthy()
    expect(screen.getByText("removed")).toBeTruthy()
    expect(screen.getByRole("button", { name: "All" }).getAttribute("aria-pressed")).toBe("true")
  })

  it("shows the looped chip and VRAM/last-used text as text only", async () => {
    const evil = "<img src=x onerror=alert(1)>"
    installFetch(() => ({
      body: listBody([
        ad({ id: evil, about: evil, aliases: ["al"], looped: ["al"], engine: { state: "loaded", pinned: false, vram_bytes: 2097152, idle_s: 600 } }),
      ]),
    }))
    render(<LoraPage />)
    await waitFor(() => expect(screen.getAllByText(evil).length).toBeGreaterThan(0))
    expect(screen.getByText("10 min ago")).toBeTruthy()
    expect(screen.getByText("2.0 MiB")).toBeTruthy()
    expect(screen.getByText("looped")).toBeTruthy()
  })

  it("engine down with rows says so; an empty 404 says no library", async () => {
    installFetch(() => ({ body: listBody([ad()], { engine_up: false }) }))
    render(<LoraPage />)
    await waitFor(() => expect(screen.getByText("The engine is not up: its state is unknown.")).toBeTruthy())
    cleanup()

    installFetch((_m, url) => (url === "/v1/lora" ? { status: 404, body: { error: { message: "this model has no LoRA library" } } } : { body: {} }))
    render(<LoraPage />)
    await waitFor(() => expect(screen.getByText("This model has no LoRA library.")).toBeTruthy())
  })
})

describe("LoraPage — actions", () => {
  it("Update sits behind the ConfirmDialog and POSTs on confirm", async () => {
    const calls = installFetch(() => ({ body: listBody([ad()]) }))
    render(<LoraPage />)
    const updateBtn = await waitFor(() => screen.getByRole("button", { name: /Update to ffffffff/ }))
    fireEvent.click(updateBtn)
    const dialog = await screen.findByRole("dialog")
    expect(within(dialog).getByText(/tested on a hidden alias/)).toBeTruthy()
    expect(within(dialog).getByText(/from aaaaaaaa to ffffffff/)).toBeTruthy()
    fireEvent.click(within(dialog).getByRole("button", { name: "Update" }))
    await waitFor(() => expect(postsTo(calls, "/v1/lora/x/update").length).toBe(1))
  })

  it("Cancel closes without posting", async () => {
    const calls = installFetch(() => ({ body: listBody([ad()]) }))
    render(<LoraPage />)
    fireEvent.click(await screen.findByRole("button", { name: /Update to ffffffff/ }))
    const dialog = await screen.findByRole("dialog")
    fireEvent.click(within(dialog).getByRole("button", { name: "Cancel" }))
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull())
    expect(postsTo(calls, "/v1/lora/x/update").length).toBe(0)
  })

  it("load/unload render only where the engine allows, and POST", async () => {
    const calls = installFetch(() => ({
      body: listBody([
        ad({ id: "unl", engine: { state: "unloaded", pinned: false, vram_bytes: null, idle_s: null } }),
        ad({ id: "pin", engine: { state: "loaded", pinned: true, vram_bytes: 1024, idle_s: 1 } }),
        ad({ id: "out", engine: { state: "loaded", pinned: false, vram_bytes: 1024, idle_s: 1 } }),
      ]),
    }))
    render(<LoraPage />)
    await waitFor(() => expect(screen.getByText("unl")).toBeTruthy())
    fireEvent.click(screen.getByRole("button", { name: "Load" }))
    await waitFor(() => expect(postsTo(calls, "/v1/lora/unl/load").length).toBe(1))
    fireEvent.click(screen.getByRole("button", { name: "Unload" }))
    await waitFor(() => expect(postsTo(calls, "/v1/lora/out/unload").length).toBe(1))
    expect(screen.getAllByRole("button", { name: "Unload" }).length).toBe(1) // the pinned one has none
  })

  it("Check for updates POSTs; disabled with an engine down and no rows", async () => {
    // checked_at gives the settle an observable signal (empty rows render nothing else)
    const first = installFetch(() => ({ body: listBody([], { engine_up: false, checked_at: 12345 }) }))
    render(<LoraPage />)
    await waitFor(() => expect(screen.getByRole("button", { name: "Check for updates" })).toBeTruthy())
    expect((screen.getByRole("button", { name: "Check for updates" }) as HTMLButtonElement).disabled).toBe(true)
    await waitFor(() => expect(screen.getByText("Checked 12345")).toBeTruthy())
    cleanup() // let the first render's fetch settle so the remount refetches

    const calls2 = installFetch(() => ({ body: listBody([ad()]) }))
    render(<LoraPage />)
    await waitFor(() => expect((screen.getByRole("button", { name: "Check for updates" }) as HTMLButtonElement).disabled).toBe(false))
    fireEvent.click(screen.getByRole("button", { name: "Check for updates" }))
    await waitFor(() => expect(postsTo(calls2, "/v1/lora/check").length).toBe(1))
    void first
  })

  it("Add adapter posts the trimmed body and closes the sheet", async () => {
    const calls = installFetch(() => ({ body: listBody([ad()]) }))
    render(<LoraPage />)
    fireEvent.click(await screen.findByRole("button", { name: "+ Add adapter" }))
    const form = await waitFor(() => document.querySelector("#javis-lora-add-form"))
    fireEvent.change(form!.querySelector("#lora-f-repo")!, { target: { value: " o/r " } })
    fireEvent.change(form!.querySelector("#lora-f-id")!, { target: { value: "newad" } })
    fireEvent.change(form!.querySelector("#lora-f-file")!, { target: { value: "w.gguf" } })
    fireEvent.submit(form!)
    await waitFor(() => expect(postsTo(calls, "/v1/lora/add").length).toBe(1))
    expect(postsTo(calls, "/v1/lora/add")[0]!.body).toEqual({ repo: "o/r", id: "newad", file: "w.gguf" })
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull())
  })
})

describe("LoraPage — operation", () => {
  it("the strip shows the op line and steps; a running op disables Update", async () => {
    installFetch(() => ({
      body: listBody([ad()], {
        operation: { kind: "update", adapter: "x", state: "running", step: "auditing", steps: ["fetching", "auditing"] },
      }),
    }))
    render(<LoraPage />)
    await waitFor(() => expect(screen.getByText("Updating x · auditing")).toBeTruthy())
    expect(screen.getByText("fetching")).toBeTruthy()
    expect(screen.getByText("auditing")).toBeTruthy()
    const btn = (await screen.findByRole("button", { name: /Update to ffffffff/ })) as HTMLButtonElement
    expect(btn.disabled).toBe(true)
  })

  it("polls at 1 s while an operation runs and 5 s idle", async () => {
    jest.useFakeTimers()
    const calls = installFetch(() => ({ body: listBody([ad()], { operation: { kind: "check", state: "running", step: "s" } }) }))
    render(<LoraPage />)
    await act(async () => {
      for (let i = 0; i < 8; i++) await Promise.resolve()
    })
    const gets = () => calls.filter((c) => c.method === "GET" && c.url === "/v1/lora").length
    expect(gets()).toBe(1)
    act(() => {
      jest.advanceTimersByTime(999)
    })
    expect(gets()).toBe(1) // 1 s cadence during the op: not yet
    act(() => {
      jest.advanceTimersByTime(1)
    })
    expect(gets()).toBe(2)
    cleanup()
    jest.useRealTimers()

    jest.useFakeTimers()
    const calls2 = installFetch(() => ({ body: listBody([ad()]) }))
    render(<LoraPage />)
    await act(async () => {
      for (let i = 0; i < 8; i++) await Promise.resolve()
    })
    const gets2 = () => calls2.filter((c) => c.method === "GET" && c.url === "/v1/lora").length
    expect(gets2()).toBe(0) // the still-in-flight fetch from the first render serves the remount
    act(() => {
      jest.advanceTimersByTime(4999)
    })
    expect(gets2()).toBe(0) // 5 s idle cadence: not yet
    act(() => {
      jest.advanceTimersByTime(1)
    })
    expect(gets2()).toBe(1)
    jest.useRealTimers()
  })
})
