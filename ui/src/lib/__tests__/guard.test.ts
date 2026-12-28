import { expect, test } from "bun:test"

import type { GuardDevice } from "@/api/types"
import { deviceName, guarding, guardText, heldBack, holdFrom, wall } from "../guard"

const ram: GuardDevice = { id: "ram1", kind: "ram", index: 1, temp: 76, alarm: 80, learnt: 77, throttled: 0, mode: "auto", auto: 76, hold: 76, rest: 25 }

test("what the guard does, in words", () => {
  expect(deviceName(ram, null)).toBe("RAM of processor 2")
  expect([heldBack(ram), guardText(ram)]).toEqual([0.2, "Rests 20% of the time"])
  expect(holdFrom(ram)).toBe("Held below 76 °C. It was seen to slow down at 77 °C.")
  expect(holdFrom({ ...ram, mode: "off", hold: null })).toBe("Not guarded.")
})

test("the shield is there only while something rests", () => {
  expect([wall(null), wall({ guard: [{ ...ram, rest: 0 }] })]).toEqual([0, 0])
  expect(guarding({ guard: [ram, { ...ram, rest: 0 }] })).toEqual([ram])
  expect(wall({ guard: [{ ...ram, rest: 1 }] })).toBeCloseTo(0.127, 2)       // it only begins
  expect(wall({ guard: [ram] })).toBeCloseTo(0.64, 2)
  expect(wall({ guard: [{ ...ram, rest: 50 }] })).toBeCloseTo(1, 5)
})
