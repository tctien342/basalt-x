import { expect, test } from "bun:test"

import type { LogLine } from "@/api/types"
import { arriving, newestFeed, said } from "../float-data"

const row = (id: number, msg: string): LogLine => ({ id, t: id, src: "eng", lvl: "info", msg }) as LogLine

test("the newest line stands first, a line of JSON and an empty one are left out", () => {
  const lines = ["s0 read 10 tokens", 'LORA {"lazy":true}', " ", "s0 done 5 tokens"].map((text, i) => ({ id: i + 1, t: i, src: "engine", level: "info" as const, text }))
  expect(said(lines).map((e) => e.lines[0].text)).toEqual(["s0 done 5 tokens", "s0 read 10 tokens"])
})
test("it goes on after the last line it has, and starts over with a server that was restarted", async () => {
  const asked: unknown[] = [], answers = [{ last: 2, lines: [row(1, "a"), row(2, "b")] }, { last: 3, lines: [row(3, "c")] }, { last: 1, lines: [] }, { last: 1, lines: [row(1, "new")] }]
  const feed = newestFeed({ logs: async (q: unknown) => { asked.push(q); return answers.shift() } } as never)
  await feed()
  expect((await feed()).map((l) => l.text)).toEqual(["a", "b", "c"])
  expect(await feed()).toEqual([])
  expect((await feed()).map((l) => l.text)).toEqual(["new"])
  expect(asked).toEqual([{ after: undefined, limit: 500 }, { after: 2, limit: 500 }, { after: 3, limit: 500 }, { after: undefined, limit: 500 }])
})
test("a few new lines slide in, a burst and the first ones do not", () => {
  const rows = (n: number) => said(Array.from({ length: n }, (_, i) => ({ id: i + 1, t: i, src: "engine", level: "info" as const, text: `word${"abcdefghij"[i]} ${"x".repeat(i)}` })))
  const two = rows(2), eight = rows(8), had = new Set(two.map((e) => e.key))
  expect(arriving(null, two).size).toBe(0)
  expect(arriving(had, rows(3)).size).toBe(1)
  expect(arriving(had, eight).size).toBe(0)
})
