import { expect, test } from "bun:test"

import { createShield, HEXES, opening, SHIELD } from "../shield"

test("the rings close while the guard holds, brake what comes to them, and open again", () => {
  const s = createShield(false)
  s.hit(0, 0, 0, 0)
  expect([s.show, s.hits.length, s.brake(0.36)]).toEqual([0, 0, 1])
  for (let i = 0; i < 300; i++) s.step(1 / 60, 1)
  expect(s.show).toBeGreaterThan(0.95)
  expect(s.brake(0.36)).toBeLessThan(s.brake(0.2))
  expect(s.brake(0.36)).toBeGreaterThan(0.1)                 // braked, never stopped: a strand always finishes its flight
  for (let i = 0; i < 20; i++) s.hit(i, 0, 1, i % 2)
  expect(s.hits.length).toBe(SHIELD.hits)
  for (let i = 0; i < 900; i++) s.step(1 / 60, 0)
  expect([s.show, s.hits.length, s.brake(0.36)]).toEqual([0, 0, 1])
})

test("a picture that stands has it at once", () => {
  const s = createShield(true)
  s.step(0, 0.6)
  expect(s.show).toBe(0.6)
  expect(HEXES.length).toBeGreaterThan(30)
  expect(opening(0)).toBe(1)                                 // nothing at rest
  expect(opening(0.5)).toBeCloseTo(0.4, 5)
  expect(opening(1)).toBeLessThan(0)                         // and all of it in full force
})
