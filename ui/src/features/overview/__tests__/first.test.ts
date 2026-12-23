import { expect, test } from "bun:test"

import type { Frame } from "@/app/engine"
import { curlFor, neverAsked } from "../first"

test("the line for a terminal names a key only where one is set, and never prints it", () => {
  expect(curlFor("http://host:8080", "m", false)).toBe(`curl http://host:8080/v1/chat/completions -H "Content-Type: application/json" -d '{"model":"m","messages":[{"role":"user","content":"Hello"}]}'`)
  expect(curlFor("http://host:8080", "m", true)).toContain('-H "Authorization: Bearer $KEY"')
})

test("after a restart the list is empty but the kept total says that something was asked", () => {
  const frame = (requests: object[], ever?: number) => ({ requests, totals: { requests: ever } }) as unknown as Frame
  expect(neverAsked(frame([], 0))).toBe(true)
  expect(neverAsked(frame([], 2970))).toBe(false)
  expect(neverAsked(frame([{ id: "r_0001" }], 0))).toBe(false)
  expect(neverAsked(frame([]))).toBe(false)
})
