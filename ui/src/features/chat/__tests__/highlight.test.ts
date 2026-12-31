import { expect, test } from "bun:test"

import { createCode, languages } from "../highlight"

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
