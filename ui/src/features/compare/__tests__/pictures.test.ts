// Which picture belongs to which page, and that one page runs at a time. Drawing and keeping them needs a browser (README).
import { expect, test } from "bun:test"

import { digest, keyOf, runner } from "../pictures"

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
