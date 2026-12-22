/**
 * ExpertCube tests (plan Task 3: "cube props") — the pure derivations
 * (cell geometry, tier counts, wave grouping/colours/labels) and the
 * component contract: accessible summary, wave chips, motion toggle state and
 * the reduced-motion pause.
 */
import { describe, expect, it } from "bun:test"
import { cleanup, fireEvent, render, screen } from "@testing-library/react"
import { afterEach } from "bun:test"

import { ExpertCube, buildCells, buildWaves } from "../ExpertCube"

const PAL_DARK = {
  tier: ["#79f2d6", "#8fbeca", "#a4b1ad", "#ffb66c"],
  idle: "112,247,220",
  prefill: "255,182,102",
  ring: "105,218,205",
  empty: "83,105,100",
  wave: ["#a0ceff", "#ff94a2", "#abd481", "#e3cb76", "#d69ff3", "#ffb66c", "#82bfcc", "#f2f2a0"],
}

afterEach(cleanup)

describe("buildCells", () => {
  it("places one cell per sampled expert in the k×k lattice with tier counts", () => {
    const map = { tier: [0, 1, 2, 3, 0, 1], total: 256, recent: [4, 0, 8, 1, 0, 2] }
    const { cells, tierCounts, sampled, cellR } = buildCells(map)
    expect(sampled).toBe(6)
    expect(tierCounts).toEqual([2, 2, 1, 1])
    expect(cells.length).toBe(6)
    // k = max(2, ceil(cbrt(6))) = 2, layers = max(2, ceil(6/4)) = 2
    expect(cells[0].x).toBeCloseTo(-0.45)
    expect(cellR).toBeCloseTo((0.3 * 1.8) / 2)
    // glow follows the recent lookup weight: 1 - exp(-4/8) > 1 - exp(-8/8)
    expect(cells[0].glow).toBeGreaterThan(cells[1].glow)
    expect(cells[1].glow).toBe(0)
  })
  it("dashes out on a missing sample", () => {
    expect(buildCells(null)).toEqual({ cells: [], tierCounts: [0, 0, 0, 0], sampled: 0, cellR: expect.any(Number) })
    expect(buildCells({ tier: [], total: 0 }).sampled).toBe(0)
  })
})

describe("buildWaves", () => {
  it("sweeps one wave per working model; a prefilling slot flips the wave to prefill", () => {
    const slots = [
      { id: 0, model: "qwen4-35b-base", state: "decoding" },
      { id: 1, model: "qwen4-35b-uncen-writer", state: "prefill" },
      { id: 2, model: "qwen4-35b-uncen-writer", state: "decoding" },
      { id: 3, model: null, state: "decoding" },
      { id: 4, model: "qwen4-35b-base", state: "idle" },
    ]
    const waves = buildWaves(slots as never, ["qwen4-35b-base", "qwen4-35b-uncen-writer"], PAL_DARK as never, "qwen4-35b-base")
    expect(waves.map((w) => w.model)).toEqual(["qwen4-35b-base", "qwen4-35b-uncen-writer"])
    expect(waves[0]).toMatchObject({ prefill: false, slots: 1, looped: false, label: "base" })
    expect(waves[1]).toMatchObject({ prefill: true, slots: 2, label: "uncen · writer" })
    // colours differ per variant, follow the catalog order
    expect(waves[0].rgb).not.toBe(waves[1].rgb)
    expect(waves[0].rgb).toBe("160,206,255") // #a0ceff — the first catalog variant
  })
  it("marks :looped twins and falls back to a name hash outside the catalog", () => {
    const waves = buildWaves(
      [{ id: 0, model: "qwen4-35b-multi:looped", state: "decoding" }] as never,
      ["qwen4-35b-base"],
      PAL_DARK as never,
      "qwen4-35b-base",
    )
    expect(waves[0].looped).toBe(true)
    expect(waves[0].label).toBe("multi · looped")
    expect(waves[0].rgb).toMatch(/^\d+,\d+,\d+$/)
  })
})

describe("ExpertCube component", () => {
  const props = {
    expertsMap: { tier: [0, 1, 2, 3], total: 256, recent: [2, 0, 4, 1] },
    variants: ["qwen4-35b-base", "qwen4-35b-uncen"],
    base: "qwen4-35b-base",
    activeSlots: [{ id: 0, model: "qwen4-35b-base", state: "decoding" }],
    reducedMotion: false,
  }

  it("carries the accessible summary (sample label + tiers + wave)", () => {
    render(<ExpertCube {...props} />)
    const canvas = screen.getByRole("img", { name: /Expert residency/ })
    const label = canvas.getAttribute("aria-label") ?? ""
    expect(label).toContain("4 of 256 experts sampled")
    expect(label).toContain("Local VRAM 1")
    expect(label).toContain("SSD 1")
    expect(label).toContain("base")
  })
  it("renders the tier inspection and the wave chip as text (never colour alone)", () => {
    render(<ExpertCube {...props} />)
    expect(screen.getByText("4 of 256 experts sampled")).toBeTruthy()
    expect(screen.getByText("Local VRAM")).toBeTruthy()
    expect(screen.getByText("Host RAM")).toBeTruthy()
    const chip = screen.getByTitle(/qwen4-35b-base · 1 slot · decode/)
    expect(chip.textContent).toContain("base")
  })
  it("the motion toggle reports and flips its paused state", () => {
    render(<ExpertCube {...props} />)
    const button = screen.getByRole("button", { name: "Pause cube motion" })
    expect(button.getAttribute("aria-pressed")).toBe("false")
    fireEvent.click(button)
    const paused = screen.getByRole("button", { name: "Play cube motion" })
    expect(paused.getAttribute("aria-pressed")).toBe("true")
  })
  it("reduced motion starts paused; the legend keeps word labels", () => {
    render(<ExpertCube {...props} reducedMotion />)
    expect(screen.getByRole("button", { name: "Play cube motion" }).getAttribute("aria-pressed")).toBe("true")
    expect(screen.getByText("active")).toBeTruthy()
    expect(screen.getByText("prefill")).toBeTruthy()
    expect(screen.getByText("idle")).toBeTruthy()
  })
  it("prefill mode tints the panel state word", () => {
    render(<ExpertCube {...props} prefillMode />)
    expect(screen.getByText("Sampled experts by home tier · brightness = recent lookups").closest("[data-mode]")?.getAttribute("data-mode")).toBe("prefill")
  })
})
