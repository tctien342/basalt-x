import { expect, test } from "bun:test"

import { createShield, HEXES, SHIELD } from "../shield"

test("the wall closes while the guard holds, brakes what comes to it, and opens again", () => {
  const s = createShield(false)
  s.hit(0, 0, 0)
  expect([s.show, s.hits.length, s.brake(0.48)]).toEqual([0, 0, 1])
  for (let i = 0; i < 120; i++) s.step(1 / 60, 1)
  expect(s.show).toBeGreaterThan(0.95)
  expect(s.brake(0.48)).toBeLessThan(s.brake(0.2))
  expect(s.brake(0.48)).toBeGreaterThan(0.1)                 // braked, never stopped: a strand always finishes its flight
  for (let i = 0; i < 20; i++) s.hit(i, 0, 1)
  expect(s.hits.length).toBe(SHIELD.hits)
  for (let i = 0; i < 600; i++) s.step(1 / 60, 0)
  expect([s.show, s.hits.length, s.brake(0.48)]).toEqual([0, 0, 1])
})

test("a picture that stands has it at once", () => {
  const s = createShield(true)
  s.step(0, 0.6)
  expect(s.show).toBe(0.6)
  expect(HEXES.length).toBeGreaterThan(30)
})
