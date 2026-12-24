import { expect, test } from "bun:test"

import { localChecks, type Draft } from "../domain"

test("a new alias's name is checked here, at once", () => {
  const of = (name: string, isNew = true) => localChecks({ name } as Draft, isNew).length
  expect(["", "new", "a b", "tên", "flash_2.x-1"].map((n) => of(n))).toEqual([0, 1, 1, 1, 0])
  expect(of("a b", false)).toBe(0)
})
