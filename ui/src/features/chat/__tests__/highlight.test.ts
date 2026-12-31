import { expect, test } from "bun:test"

import { createCode, inTurn, languages } from "../highlight"

test("a text that came before the languages were there stands once when it gets its colours", async () => {
  const box = document.createElement("code"), view = createCode(box)
  const loading = languages()
  view.draw("python", "print(1", false)
  view.draw("python", "print(1) # one", false)
  await loading
  view.draw("python", "print(1) # one\nx = 2", true)
  expect(box.textContent).toBe("print(1) # one\nx = 2")
  expect(box.querySelector("span")).not.toBeNull()
})
test("what is put off runs one after another, each in a task of its own, and can be called off", async () => {
  const done: string[] = []
  inTurn(() => { done.push("a") })
  const off = inTurn(() => { done.push("b") })
  inTurn(() => { done.push("c") })
  off()
  expect(done).toEqual([])
  await new Promise((r) => setTimeout(r, 20))
  expect(done).toEqual(["a", "c"])
})
