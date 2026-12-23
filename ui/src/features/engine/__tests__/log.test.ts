import { expect, test } from "bun:test"

import { createApi } from "@/api/client"
import type { LogStreamFrame } from "@/api/types"
import { addFrame, asText, errorFeed, filterLines, followLog, recentErrors, toLine } from "../log-data"

const raw = (id: number, over: object = {}) => ({ id, t: 1000 + id, src: "srv", lvl: "info", msg: `line ${id}`, ...over })

test("lines read without the engine's own date", () => {
  expect(toLine(raw(1, { src: "eng", msg: "12-22 07:35:59 basalt serve: ready" }))).toEqual({ id: 1, t: 1001, src: "engine", level: "info", text: "basalt serve: ready" })
})
test("frames append without doubles, a restart starts over, dropped lines are said", () => {
  const a = addFrame([], { lines: [raw(1), raw(2)] })
  expect(addFrame(a, { lines: [raw(2), raw(3)] }).map((l) => l.id)).toEqual([1, 2, 3])
  expect(addFrame(a, { lines: [] })).toBe(a)
  expect(addFrame(a, { reset: true, lines: [raw(1)] }).map((l) => l.src)).toEqual(["console", "server"])
  expect(addFrame(a, { dropped: true, lines: [raw(9)] }).map((l) => l.src)).toEqual(["server", "server", "console", "server"])
  expect(addFrame(a, { lines: [raw(3), raw(4)] }, 2).map((l) => l.id)).toEqual([3, 4])
})
test("filter by level and text, and copy as text", () => {
  const lines = addFrame([], { lines: [raw(1), raw(2, { lvl: "warn", msg: "low memory" }), raw(3, { lvl: "err", msg: "Engine died" })] })
  expect(filterLines(lines, "warn", "").map((l) => l.id)).toEqual([2])
  expect(filterLines(lines, "all", "ENGINE").map((l) => l.id)).toEqual([3])
  expect(asText(filterLines(lines, "err", ""))).toMatch(/^\d\d:\d\d:\d\d server ERROR Engine died$/)
})
test("the stream resumes after the last line it got", async () => {
  const urls: string[] = [], stop = new AbortController(), got: LogStreamFrame[] = []
  const client = createApi({ getKey: () => "", fetchImpl: (async (url: string) => {
    urls.push(url)
    if (urls.length === 2) stop.abort()
    return new Response(`event: logs\ndata: {"lines":[],"next":7,"instance_id":"a"}\n\n`)
  }) as unknown as typeof fetch })
  await followLog(client, (f) => got.push(f), () => {}, stop.signal, 1)
  expect(urls).toEqual(["/api/logs/stream?after=0", "/api/logs/stream?after=7&instance=a"])
  expect(got).toHaveLength(1)
})
test("recent errors: errors of the last hour and failed requests, newest first", async () => {
  const urls: string[] = []
  const feed = errorFeed(createApi({ getKey: () => "", fetchImpl: (async (url: string) => {
    urls.push(url)
    return Response.json({ lines: urls.length === 1 ? [raw(1), raw(2, { lvl: "err" })] : [raw(3, { lvl: "err" })], last: urls.length + 1 })
  }) as unknown as typeof fetch }))
  await feed()
  const lines = await feed()
  expect(urls).toEqual(["/api/logs?limit=500", "/api/logs?after=2&limit=500"])
  const out = recentErrors(lines, [{ id: "r1", finish: "error", time: 1100 }, { id: "r2", finish: "stop", time: 1100 }], 1003 + 3600)
  expect(out.map((p) => p.src)).toEqual(["request", "server"])
})

test("a traceback is one error, told by its last line", () => {
  const texts = ["Traceback (most recent call last):", '  File "a.py", line 1, in <module>', "    f()", "NameError: name 'f' is not defined", "error: another one"]
  const lines = texts.map((text, id) => ({ id, t: 100, src: "server", level: "err" as const, text }))
  expect(recentErrors(lines, [], 200).map((p) => p.text).sort()).toEqual([texts[3], texts[4]])
})
