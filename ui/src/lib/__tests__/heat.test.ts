import { expect, test } from "bun:test"

import { hot, slowed, slowText } from "../heat"

const ram = (...rows: [number, number | null][]) => rows.map(([temp, throttled], channel) => ({ cpu: 0, channel, temp, throttled }))
const none = { cpu: [], ssd: [], ram_errors: null }

test("nothing is slowed, or nothing is known", () => {
  for (const hw of [null, {}, { gpus: [{ throttle: "" }, {}], thermals: null }, { thermals: { ...none, ram: ram([77, 0.004], [60, null]), ssd: [{ temp: 84, limit: 85 }] } }]) expect([slowed(hw), hot(slowed(hw))]).toEqual([[], null])
})
test("a memory channel that stands still makes the blocks in RAM red, with its own temperature", () => {
  const all = slowed({ thermals: { ...none, ram: ram([80, 0], [77, 0.11]) } })
  expect(all.map((s) => [s.place, s.share, s.temp, slowText(s)])).toEqual([["ram", 0.11, 77, "Throttled 11%"]])
  expect(hot(all)).toMatchObject({ gpu0: 0, gpu1: 0, table: 0 })
  expect(hot(all)!.ram).toBeCloseTo(0.732)
})
test("a card at its power limit is said, but nothing burns; one that is too hot does", () => {
  const all = slowed({ gpus: [{ throttle: "power cap", temp: 60 }, { throttle: "power cap, thermal", temp: 88 }] })
  expect(all.map((s) => [s.place, s.capped])).toEqual([["gpu0", true], ["gpu1", false]])
  expect(hot(all)).toEqual({ gpu0: 0, gpu1: 1, ram: 0, table: 0 })
  expect(hot(all.slice(0, 1))).toBeNull()
})
test("a slow processor holds up the experts in RAM, a hot SSD the table", () => {
  expect(hot(slowed({ thermals: { ram: [], cpu: [{ cpu: 0, temp: 92, throttled: 0.5 }], ssd: [{ temp: 85, limit: 85 }], ram_errors: 0 } }))).toEqual({ gpu0: 0, gpu1: 0, ram: 1, table: 1 })
})
