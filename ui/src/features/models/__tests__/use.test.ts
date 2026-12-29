import { describe, expect, it } from "bun:test"

import type { SlotRow } from "@/api/types"
import { roomOf, type Adapter } from "../domain"
import { layersOf, usageOf } from "../use"

describe("an alias in the list", () => {
  it("names the slots that answer for it and how often it was asked for", () => {
    const slots = [{ is_processing: true, model: "a", state: "decoding", tok_s: 70 }, { is_processing: false, model: "a" }, { is_processing: true, model: "b" }, { is_processing: true, model: "a", state: "prefill", tok_s: 9 }] as unknown as SlotRow[]
    expect(usageOf("a", slots, [{ model: "a", time: 5 }, { model: "b", time: 9 }, { model: "a", time: 7 }])).toEqual({
      slots: [{ at: 0, reading: false, rate: 70 }, { at: 3, reading: true, rate: null }], asked: 2, of: 3, last: 7,
    })
    expect(usageOf("a", [], [{ model: "a", time: 9, path: null }, { model: "a", time: 5, path: "/v1/messages" }])).toEqual({ slots: [], asked: 1, of: 1, last: 5 })
    expect(usageOf("c", undefined, undefined)).toEqual({ slots: [], asked: 0, of: 0, last: null })
  })
  it("is built from the model up, an adapter as thick as it is strong", () => {
    const layers = layersOf({ adapters: ["x", "y"], instructions: "Be short.", skills: ["s", { id: "t" }] }, (id) => (id === "x" ? 1 : 9))
    expect(layers.map((l) => [l.key, l.weight, l.count])).toEqual([["base", 1, 1], ["x", 0.5, 1], ["y", 1, 1], ["+text", 0, 1], ["+skills", 0, 2]])
  })
})

describe("the room on card 0", () => {
  const MIB = 1048576, a = (id: string, mib: number, state = "loaded") => ({ id, kind: "lora", engine_bytes: mib * MIB, engine: { state, table_bytes: null } }) as unknown as Adapter
  it("counts what is loaded, and what goes over the memory set aside", () => {
    const arena = [{ dev: 1, total_mib: 9 }, { dev: 0, total_mib: 100 }]
    expect(roomOf([a("s", 10), a("off", 50, "unloaded"), a("l", 30)], arena)).toEqual({ parts: [{ id: "l", bytes: 30 * MIB }, { id: "s", bytes: 10 * MIB }], total: 100 * MIB, free: 60 * MIB, over: 0 })
    expect(roomOf([a("l", 130)], arena)).toMatchObject({ free: 0, over: 30 * MIB })
    expect(roomOf([a("l", 130)], [])).toBeNull()
  })
})
