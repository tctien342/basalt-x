// Which picture belongs to which page, and that one page runs at a time. Drawing and keeping them needs a browser (README).
import { expect, test } from "bun:test"

import { asFile, digest, keyOf, runner } from "../pictures"

test("a picture is found by its code, its kind and its width, and an SVG has one for all widths", () => {
  const page = "<!doctype html><p>a", keys = [keyOf(page, "html", "desktop"), keyOf(page, "html", "phone"), keyOf(page, "html", "desktop", true), keyOf(`${page} `, "html", "desktop"), keyOf(page, "svg", "desktop")]
  expect(new Set(keys).size).toBe(5)
  expect(keyOf(page, "svg", "phone")).toBe(keyOf(page, "svg", "desktop"))
  expect(keyOf(page, "html", "desktop")).toBe(keys[0])
})
test("texts that differ in one letter have other names", () => {
  const long = "x".repeat(5000)
  expect(new Set(Array.from({ length: 2000 }, (_, i) => digest(`${long.slice(0, i)}y${long.slice(i)}`))).size).toBe(2000)
})
test("one page runs at a time, and only the one that runs can end it", () => {
  const seen: string[] = [], stop = runner.subscribe(() => seen.push(runner.now()))
  runner.take("a"); runner.take("b"); runner.leave("a")
  expect(runner.now()).toBe("b")
  runner.leave("b"); stop()
  expect(seen).toEqual(["a", "b", ""])
})
test("a drawing is a picture by itself, as large as its window lets it be", async () => {
  const made = asFile('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 300" width="400" height="300"><rect width="9" height="9"/></svg>', 1200, 800)!
  expect([Math.round(made.w), made.h, made.moves, made.small.type]).toEqual([1067, 800, false, "image/svg+xml"])
  expect(await made.small.text()).toContain('viewBox="0 0 400 300"')
  expect(asFile('<svg xmlns="http://www.w3.org/2000/svg" width="40" height="20"><animate/></svg>', 400, 400)).toMatchObject({ w: 400, h: 200, moves: true })
  expect(asFile('<svg xmlns="http://www.w3.org/2000/svg"/>', 400, 400)).toBeNull()
  expect(asFile("<p>no drawing</p>", 400, 400)).toBeNull()
})
