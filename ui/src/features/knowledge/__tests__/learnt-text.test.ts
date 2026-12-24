import { expect, test } from "bun:test"

import { learntText, type Source } from "../domain"

test("steps that run at the same time are both told", () => {
  const writing = { step: "facts", done: 3, total: 9, facts: 40, why: "", beside: [{ step: "sorting", done: 10, total: 30 }] }
  expect(learntText({ writing } as unknown as Source)).toBe("Picking facts, 40 from 3 of 9 sections. Sorting the facts: what the model knows and what is worth learning, 10 of 30")
  expect(learntText({ writing: { ...writing, why: "a request is running" } } as unknown as Source)).toBe("a request is running")
})
