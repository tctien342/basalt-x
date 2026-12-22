/**
 * KPI formatting (plan Task 3 step 5): the vanilla basalt-x.js ports —
 * units, scope captions and the missing-value dash — plus the readings that
 * feed the KPI row (stateWord, cacheChip, decode/prefill/prefix/VRAM tiles).
 */
import { describe, expect, it } from "bun:test"

import type { Metrics } from "@/api/types"

import {
  busyStats,
  clock,
  dur,
  fmt,
  gib,
  kvPool,
  kt,
  lim,
  memorySize,
  nice,
  reading,
  r0,
  shortCpu,
  shortGpu,
  slotDecodeMode,
  slotPhase,
  stats,
  tail,
  tick,
} from "../format"
import { buildKpis, cacheChip, decodeTile, engineStateTile, prefillTile, prefixTile, slotsTile, stateWord, vramTile, visionBadge } from "../readings"

describe("vanilla formatters", () => {
  it("fmt groups with fixed decimals and dashes missing values", () => {
    expect(fmt(1842)).toBe("1,842")
    expect(fmt(68.456, 2)).toBe("68.46")
    expect(fmt(0)).toBe("0")
    expect(fmt(null)).toBe("-")
    expect(fmt(undefined)).toBe("-")
    expect(fmt("x")).toBe("-")
  })
  it("gib/kt/lim/tick shorten with their vanilla shapes", () => {
    expect(gib(34.2 * 1024 ** 3)).toBe("34.2")
    expect(gib(null)).toBe("-")
    expect(kt(41_200)).toBe("41.2k")
    expect(kt(262_000)).toBe("262k")
    expect(kt(999)).toBe("999")
    expect(lim(8192)).toBe("8,192")
    expect(lim(41_200)).toBe("41.2k")
    expect(tick(1500)).toBe("1.5k")
    expect(tick(8192)).toBe("8.2k")
    expect(tick(999)).toBe("999")
  })
  it("memorySize/reading/r0 carry units and dashes", () => {
    expect(memorySize(34.2 * 1024 ** 3)).toBe("34.20 GiB")
    expect(memorySize(512 * 1024 ** 2)).toBe("512.0 MiB")
    expect(memorySize(-1)).toBe("—")
    expect(reading(117.2, " tok/s", 1)).toBe("117.2 tok/s")
    expect(reading(null, " s")).toBe("—")
    expect(r0(67.6)).toBe("68")
    expect(r0(null)).toBe("-")
  })
  it("dur/clock format durations and times", () => {
    expect(dur(45_000)).toBe("45 s")
    expect(dur(754_000)).toBe("13 min")
    expect(dur(5_400_000)).toBe("1.5 h")
    expect(dur(0)).toBe("-")
    expect(clock(new Date(2026, 11, 21, 14, 22, 7).getTime())).toBe("14:22:07")
  })
  it("shortGpu/shortCpu trim marketing names", () => {
    expect(shortGpu("NVIDIA GeForce RTX 5090")).toBe("RTX 5090")
    expect(shortCpu("13th Gen Intel(R) Core(TM) i7-13700K")).toBe("13th Gen Intel Core i7-13700K")
  })
  it("nice picks the STEPS ceiling; tail pads to the 60-sample window", () => {
    expect(nice(117)).toBe(150)
    expect(nice(1842)).toBe(3000)
    const t = tail([1, 2, 3])
    expect(t.length).toBe(60)
    expect(t[57]).toBe(1)
    expect(t[59]).toBe(3)
    expect(tail([null, NaN, 5])).toEqual([...Array(57).fill(null), null, null, 5])
  })
  it("stats/busyStats summarise finite samples", () => {
    expect(stats([1, 2, null, 3])).toEqual({ min: 1, max: 3, avg: 2, last: 3 })
    expect(stats([])).toBeNull()
    expect(busyStats([0, 4, null, 8])?.avg).toBe(6)
  })
})

describe("phase + pool readings", () => {
  it("slotPhase/slotDecodeMode state the word, never colour alone", () => {
    expect(slotPhase({ state: "decoding" })).toBe("Decode")
    expect(slotPhase({ state: "prefill" })).toBe("Prefill")
    expect(slotPhase({ state: "idle" })).toBe("Idle")
    expect(slotPhase({ state: "weird" })).toBe("Unknown")
    expect(slotDecodeMode({ state: "decoding", decode_mode: "SGEN" })).toBe("SGEN")
    // decode_mode says nothing while the slot reads a prompt
    expect(slotDecodeMode({ state: "prefill", decode_mode: "SGEN" })).toBe("")
    expect(slotDecodeMode({ state: "decoding", decode_mode: "XX" })).toBe("")
  })
  it("kvPool only reports a consistent physical pool", () => {
    expect(kvPool({ kv_pool: { used_cells: 10, free_cells: 2, total_cells: 12 } })).not.toBeNull()
    expect(kvPool({ kv_pool: { used_cells: 10, free_cells: 2, total_cells: 0 } })).toBeNull()
    expect(kvPool({ kv_pool: null })).toBeNull()
  })
})

describe("KPI tiles", () => {
  const base: Metrics = {
    engine: { model: "qwen4-35b-base", max_context: 262_144, expert_total: 256 },
    live: { state: "generating", tok_s: 117.2, phase: "", slots: { total: 4, active: 2, queue_depth: 0 } },
    requests: [],
    best: {},
    experts_map: null,
    gaps: null,
  }

  it("state tile: the word, the model scope, loading/queued annotations", () => {
    const tile = engineStateTile(base)
    expect(tile.label).toBe("State")
    expect(tile.value).toBe("Generating")
    expect(tile.scope).toBe("qwen4-35b-base")
    expect(engineStateTile({ ...base, live: { state: "loading", load: { kind: "weights", percent: 42 } } }).value).toBe("Loading")
    expect(engineStateTile({ ...base, live: { state: "loading", load: { kind: "wake" } } }).value).toBe("Waking up")
    expect(engineStateTile({ ...base, live: { ...base.live, queued: 3 } }).value).toBe("Generating · 3 queued")
    expect(engineStateTile({ ...base, live: { state: "unloaded" }, models: [{ id: "m", status: { value: "unloaded" } }] }).value).toBe("No model")
  })
  it("stateWord annotates the single running request's phase", () => {
    expect(stateWord({ state: "generating", phase: "thinking", slots: { active: 1 } }, "Generating")).toEqual(["Thinking", ""])
    expect(stateWord({ state: "generating", phase: "answering", slots: { active: 1 } }, "Generating")).toEqual(["Answering", ""])
    expect(stateWord({ state: "generating", phase: "writing a tool call: x", slots: { active: 1 } }, "Generating")).toEqual(["Tool call", "Tool call: x"])
    // with several running requests one phase would stand for all — no annotation
    expect(stateWord({ state: "generating", phase: "thinking", slots: { active: 2 } }, "Generating")).toEqual(["Generating", ""])
  })
  it("decode tile: live rate while generating, else the last request's, with scope", () => {
    const one = decodeTile(base, [{ id: 0, is_processing: true, state: "decoding", decode_mode: "GEN" }])
    expect(one.value).toBe("117.2")
    expect(one.unit).toBe("tok/s")
    expect(one.label).toBe("Decode · GEN")
    expect(one.scope).toBe("1 slot · GEN")
    const all = decodeTile(base, [
      { id: 0, is_processing: true, state: "decoding", decode_mode: "GEN" },
      { id: 1, is_processing: true, state: "decoding", decode_mode: "GEN" },
    ])
    expect(all.label).toBe("Decode · All slots")
    expect(all.scope).toBe("2 slots")
    const last = decodeTile({ ...base, live: { state: "idle" } }, [])
    expect(last.label).toBe("Decode")
    expect(last.value).toBe("-")
    const withLast = decodeTile({ ...base, live: { state: "idle" }, requests: [{ id: "r", finish: "stop", decode_tok_s: 98.5 }] }, [])
    expect(withLast.label).toBe("Decode · Last request")
    expect(withLast.value).toBe("98.5")
  })
  it("prefill tile: live mean while reading, else the last request's fresh rate", () => {
    expect(prefillTile({ ...base, live: { state: "reading", prefill_tok_s_mean: 1842 } }).value).toBe("1,842")
    expect(prefillTile({ ...base, live: { state: "reading", prefill_tok_s_mean: 1842 } }).label).toBe("Prefill")
    const r = prefillTile({
      ...base,
      live: { state: "idle" },
      requests: [{ id: "r", prompt_tokens: 1000, reused: 200, prompt_ms: 500, finish: "stop" }],
    })
    expect(r.label).toBe("Prefill · Last request")
    expect(r.value).toBe("1,600")
    expect(r.scope).toBe("1,000 tok in 0.50 s")
  })
  it("slots tile: active/total with the queued count and the cache chip", () => {
    const tile = slotsTile(base)
    expect(tile.value).toBe("2/4")
    expect(tile.scope).toContain("Queued 0")
    const cached = slotsTile({
      ...base,
      conversation: { parked: 3, bytes: 16 * 1024 ** 3, evictions: 1, restored: 512, restored_ms: 40 },
    })
    expect(cached.scope).toContain("3 chats cached · 16.0 GiB")
    expect(cached.title).toContain("3 conversations cached, 16.0 GiB")
    expect(cached.title).toContain("1 evicted to make room")
    expect(cached.title).toContain("last restore: 512 tokens in 40 ms")
    // no chip while the engine is not loaded
    expect(cacheChip({ parked: 2, bytes: 1 }, { state: "asleep" })).toBeNull()
    expect(cacheChip(null, { state: "generating" })).toBeNull()
  })
  it("prefix tile: last-request hit percent with a meter; dash when unreported", () => {
    const tile = prefixTile({ ...base, requests: [{ id: "r", prompt_tokens: 1000, reused: 684, prompt_ms: 300 }] })
    expect(tile.value).toBe("68.40%")
    expect(tile.meter?.fraction).toBeCloseTo(0.684)
    expect(prefixTile(base).value).toBe("-")
    expect(prefixTile(base).meter).toBeUndefined()
  })
  it("vram tile: summed GPUs with the expert/KV split scope", () => {
    const tile = vramTile({
      ...base,
      hardware: {
        gpus: [
          { index: 0, mem_used: 30 * 1024 ** 3, mem_total: 48 * 1024 ** 3, vram_parts: { experts: 6.1 * 1024 ** 3, kv: 2 * 1024 ** 3 } },
          { index: 1, mem_used: 4.2 * 1024 ** 3, mem_total: 24 * 1024 ** 3, vram_parts: { experts: 1 * 1024 ** 3 } },
        ],
      },
    })
    expect(tile.value).toBe("34.2/72.0")
    expect(tile.unit).toBe("GiB")
    expect(tile.scope).toContain("experts 7.1")
    expect(tile.scope).toContain("KV 2.0 GiB")
    expect(tile.title).toBe("GPU 0: 30.0 / 48.0 GiB\nGPU 1: 4.2 / 24.0 GiB")
    expect(vramTile({ ...base, hardware: { gpus: [] } }).value).toBe("-")
  })
  it("buildKpis yields the six tiles in display order", () => {
    const keys = buildKpis(base, []).map((t) => t.key)
    expect(keys).toEqual(["state", "decode", "prefill", "slots", "prefix", "vram"])
  })
  it("visionBadge carries the route and the encoder's own time", () => {
    expect(visionBadge({ vision_route: "cache", vision_encode_ms: 12 })).toEqual({
      route: "cache",
      ms: 12,
      title: "Image encoding reused from cache; encoder 12.0 ms (encoder time, not request wall time)",
    })
    expect(visionBadge({})).toBeNull()
    expect(visionBadge({ vision_route: "cpu" })?.route).toBe("cpu")
  })
})
