import { expect, it } from "bun:test"

import { effortFor, effortsOf } from "../store"

it("offers an alias's own modes, auto first, and asks for its default when the chosen one is not there", () => {
  const own = { id: "a", own: true, efforts: ["auto", "xhigh", "low", "none"], usual: "auto" }, plain = { id: "b", efforts: ["xhigh", "medium", "low", "none"], usual: "xhigh" }
  expect(effortsOf(own, "max")).toEqual(["auto", "xhigh", "low", "none"])
  expect([effortFor(own, "max"), effortFor(own, "low")]).toEqual(["auto", "low"])
  expect(effortsOf(plain, "max")).toEqual(["max", "xhigh", "medium", "low", "none"])
  expect([effortFor(plain, "auto"), effortFor(plain, "max"), effortFor(undefined, "auto"), effortFor(undefined, "low")]).toEqual(["xhigh", "max", "max", "low"])
})
