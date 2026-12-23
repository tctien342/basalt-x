import { expect, test } from "bun:test"

import { curlFor } from "../first"

test("the line for a terminal names a key only where one is set, and never prints it", () => {
  expect(curlFor("http://host:8080", "m", false)).toBe(`curl http://host:8080/v1/chat/completions -H "Content-Type: application/json" -d '{"model":"m","messages":[{"role":"user","content":"Hello"}]}'`)
  expect(curlFor("http://host:8080", "m", true)).toContain('-H "Authorization: Bearer $KEY"')
})
