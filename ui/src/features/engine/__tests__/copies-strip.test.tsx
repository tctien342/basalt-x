/** The 2-bit copies under their setting: nothing used, idle, in use, on the way to another size. */
import { act, cleanup, render, screen } from "@testing-library/react"
import { afterEach, beforeEach, expect, test } from "bun:test"
import { MemoryRouter } from "react-router"

import type { EngineSetting, ExpertCopies } from "@/api/types"
import type { CopiesLately } from "@/app/copies-meter"
import type { Frame } from "@/app/engine"
import { TooltipProvider } from "@/components/ui/tooltip"
import { CopiesStrip } from "../copies-strip"
import { Settings } from "../settings"

const GIB = 1024 ** 3, copy = GIB / 1000
const never: ExpertCopies = { held: 6000, room: 8000, target: 8000, experts: 24_000, bytes: copy, linked: 0, loading: 0, loaded: 6000, missed: 2_000_000, allowed: 0, used: 0, read_missed: 0, read_used: 0 }
const asked = { ...never, allowed: 1_000_000, used: 680_000 }, quiet: CopiesLately = { missed: 0, allowed: 0, used: 0, read_missed: 0, read_used: 0, seconds: 5 }
const size: EngineSetting = { key: "q2-cache-gib", group: "cpu", label: "x", help: "", type: "int", value: 8, default: 8, min: 0, max: 32, step: 1, unit: "GiB", source: "engine", hot: true, changed: false }

const realFetch = globalThis.fetch
let aliases: object[] | null = null, settings: EngineSetting[] = []
beforeEach(() => {
  globalThis.fetch = (async (url: string) => url.includes("/v1/lora/aliases") && aliases ? Response.json({ aliases, base: "m" })
    : url.includes("/v1/engine/settings") ? Response.json({ settings }) : Response.json({ error: { message: "not found" } }, { status: 404 })) as unknown as typeof fetch
})
afterEach(() => { cleanup(); globalThis.fetch = realFetch })
const show = async (c: ExpertCopies, lately?: CopiesLately) => {
  const { container } = render(<MemoryRouter><CopiesStrip c={c} lately={lately} /></MemoryRouter>)
  await act(() => new Promise((r) => setTimeout(r, 5)))
  return { text: container.textContent!, runs: container.querySelectorAll(".copy-run").length, lane: container.querySelector("[data-lane]")!.getAttribute("data-lane") }
}

test("never used: no rate, and where to switch the copies on", async () => {
  aliases = [{ name: "m", defaults: {} }, { name: "m-code", defaults: { missed_q2: "off", prompt_mode: "quality" } }]
  const { text, runs } = await show(never, quiet)
  expect(text).toContain("No alias uses the copies. Switch them on")
  expect(screen.getByRole("link", { name: "Models page" }).getAttribute("href")).toBe("/models")
  expect(screen.getAllByText("Not used yet")).toHaveLength(2)
  expect(text).toContain("2M experts were missed")
  expect([text.includes("%"), runs]).toEqual([false, 0])
})
test("never used although an alias may: that is said, not that none does; unknown aliases are not judged", async () => {
  aliases = [{ name: "m-code", defaults: { prompt_mode: "performance" } }]
  expect((await show(never)).text).toContain("1 alias may use the copies")
})
test("idle: the rate since the start, and nothing moves", async () => {
  const { text, runs, lane } = await show(asked, quiet)
  expect(text).toContain("68%hits since the start")
  expect(text).toContain("680K of 1M, none asked for now")
  expect([runs, lane, text.includes("Switch them on")]).toEqual([0, "still", false])
})
test("in use: the rate of the last seconds comes first, and the experts run", async () => {
  const { text, runs, lane } = await show(asked, { ...quiet, missed: 900, allowed: 500, used: 400 })
  expect(text).toContain("80%hits, last seconds")
  expect(text).toContain("68% since the start")
  expect([runs > 0, lane]).toEqual([true, "busy"])
})
test("asked for and none was there: 0%, and no copy runs", async () => {
  const { text, runs } = await show(asked, { ...quiet, allowed: 500 })
  expect(text).toContain("0%hits, last seconds")
  expect(runs).toBe(0)
})
test("on the way to another size: the bar spans both, and the words name them", async () => {
  expect((await show({ ...asked, target: 24_000 })).text).toContain("Growing to 24.0 GiB, 8.0 GiB so far")
  expect(screen.getByRole("img").getAttribute("aria-label")).toBe("6,000 copies in 8,000 places, 24,000 places wanted")
  cleanup()
  expect((await show({ ...asked, target: 2000 })).text).toContain("Shrinking to 2.0 GiB, 8.0 GiB left")
})
test("the strip stands under the setting, with a control or as a fact, and is left out where the engine has no copies", async () => {
  const page = async (s: EngineSetting, expert_copies: ExpertCopies | null) => {
    cleanup(); settings = [s]
    render(<MemoryRouter initialEntries={["/engine/settings?open=speed&q=2-bit"]}><TooltipProvider><Settings live frame={{ engine: {}, live: { state: "idle" }, requests: [], expert_copies } as unknown as Frame} /></TooltipProvider></MemoryRouter>)
    await act(() => new Promise((r) => setTimeout(r, 5)))
    return [!!screen.queryByRole("textbox", { name: "Memory for 2-bit copies" }), !!screen.queryByRole("region", { name: "2-bit copies now" })]
  }
  expect(await page(size, asked)).toEqual([true, true])
  expect(await page({ ...size, hot: false }, asked)).toEqual([false, true])
  expect(await page(size, null)).toEqual([true, false])
})
