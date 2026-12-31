import { expect, test } from "bun:test"

import { watch } from "../frames"

test("one frame at a time gets something new to run, and one that goes gives its turn on", async () => {
  const order: string[] = [], none = { ask() {}, down() {} }, a = watch(none), b = watch(none), c = watch(none)
  const free = await a.turn()
  void b.turn().then(() => order.push("b"))
  void c.turn().then((f) => { order.push("c"); f() })
  await Promise.resolve()
  expect(order).toEqual([])
  free()
  await new Promise((r) => setTimeout(r))
  expect(order).toEqual(["b"])
  b.stop()
  await new Promise((r) => setTimeout(r))
  expect(order).toEqual(["b", "c"])
  free()                                 // a second time does nothing
  a.stop(); c.stop()
})
