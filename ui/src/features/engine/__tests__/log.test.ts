import { describe, expect, it, test } from "bun:test"

import { createApi } from "@/api/client"
import type { LogStreamFrame } from "@/api/types"
import { addFrame, addFrames, asText, errorFeed, filterLines, followLog, recentErrors, toLine, foldLines, moments, troubles, wordsOf } from "../log-data"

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

describe("reading the log", () => {
  const line = (id: number, text: string, level: "info" | "warn" | "err" = "info", t = id) => ({ id, t, src: "engine", level, text })
  it("folds lines that keep coming in a few shapes, never a request, a warning or an error", () => {
    const load = Array.from({ length: 12 }, (_, i) => line(i + 1, i % 2 ? `load: weights ${i} of 90` : `load: share ram ${i}`))
    const rest = [line(13, "loaded"), line(14, "s1 done  pp=1/2c"), line(15, "s1 done  pp=3/4c"), line(16, "s2 done  pp=3/4c"), line(17, "s2 done  pp=3/9c"), line(18, "s1 done  pp=3/9c"), ...[19, 20, 21, 22, 23].map((i) => line(i, `slow: ${i} ms`, "warn"))]
    expect(foldLines([...load, ...rest]).map((e) => [e.key, e.lines.length, e.shapes])).toEqual([[1, 12, 2], ...rest.map((l) => [l.id, 1, 1])])
  })
  it("loses no line, wherever a run begins or ends", () => {
    const lines = Array.from({ length: 200 }, (_, i) => line(i + 1, (i * 7) % 5 < 3 ? `a ${i}` : (i * 13) % 11 < 4 ? `word${"x".repeat(i % 6)}` : `b ${i} c`))
    expect(foldLines(lines).flatMap((e) => e.lines.map((l) => l.id))).toEqual(lines.map((l) => l.id))
  })
  it("counts the lines over time", () => {
    const lines = [line(1, "a 1", "info", 100), line(2, "a 2", "info", 101), line(3, "too slow 9", "warn", 109), line(4, "b", "info", 110)]
    const spans = moments(lines, 2)
    expect(spans.map((m) => [m.info, m.warn, m.err, m.id])).toEqual([[2, 0, 0, 1], [1, 1, 0, 3]])
    expect(moments(lines.slice(0, 1))).toEqual([])
  })
  it("shows a kind of warning by its newest line, errors first, and no plain line", () => {
    const lines = [line(1, "a 1"), line(2, "slow by 5 ms", "warn"), line(3, "error: lost 7", "err"), line(4, "basalt serve: warning: slow by 9 ms", "warn"), line(5, "a 2"), line(6, "s1 done  tg=0  end=error")]
    expect(troubles(lines).map((k) => [k.level, k.count, k.text, k.find])).toEqual([["err", 1, "lost 7", "lost"], ["warn", 2, "slow by 9 ms", "slow by"]])
  })
  it("weighs the words of a line and changes none", () => {
    const text = "s1 done  pp=8226/0c 7.2s 1148t/s  end=stop  hit=57.4%  /srv/qwen3.8-x2/a.bin (Δ 3)"
    for (const q of ["", "END", "8226", "nothing here"]) expect(wordsOf(text, q).map((w) => w.text).join("")).toBe(text)
    expect(wordsOf("tg=24 36.3t/s", "").map((w) => [w.text, w.kind])).toEqual([["tg=", "name"], ["24", "figure"], [" ", "plain"], ["36.3t/s", "figure"]])
    expect(wordsOf("KV pool", "pool").at(-1)).toEqual({ text: "pool", kind: "found" })
  })
})

test("a traceback is one error, told by its last line", () => {
  const texts = ["Traceback (most recent call last):", '  File "a.py", line 1, in <module>', "    f()", "NameError: name 'f' is not defined", "error: another one"]
  const lines = texts.map((text, id) => ({ id, t: 100, src: "server", level: "err" as const, text }))
  expect(recentErrors(lines, [], 200).map((p) => p.text).sort()).toEqual([texts[3], texts[4]])
})

test("many frames together give what they give one after the other", () => {
  const line = (id: number) => ({ id, t: id, src: "eng", lvl: "info", msg: `line ${id}` }), frames = [{ lines: [line(1), line(2)] }, { lines: [line(3)] }, { lines: [line(9)], dropped: true }, { lines: [line(10)] }, { reset: true, lines: [line(1)] }, { lines: [line(2)] }] as unknown as Parameters<typeof addFrames>[1]
  for (let n = 1; n <= frames.length; n++) expect(addFrames([], frames.slice(0, n))).toEqual(frames.slice(0, n).reduce((all, f) => addFrame(all, f), [] as ReturnType<typeof addFrame>))
})
