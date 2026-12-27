import { expect, test } from "bun:test"
import { readFileSync } from "node:fs"
import { join } from "node:path"

import type { CacheRow, CachesResponse } from "@/api/types"
import { figures, GROUPS, grouped, lanes, noteOf, sizeOf, TEXT, textOf } from "../caches"

const row = (key: string, more: Partial<CacheRow> = {}): CacheRow => ({ key, place: "ram", bytes: 0, room: 0, reset: true, ...more })

test("every cache the engine and the server name has its words and a group", () => {
  const root = join(import.meta.dir, "../../../../.."), read = (f: string) => readFileSync(join(root, f), "utf8")
  const engine = ["src/program/serve/cache_command.cpp", "src/models/qwen4exp/serve/caches.cpp"].flatMap((f) => [...read(f).matchAll(/\.key = "([a-z-]+)"/g)].map((m) => m[1]))
  const server = [...read("serve/caches.py").matchAll(/"key": "([a-z-]+)", "place"/g)].map((m) => m[1])
  expect(engine.length).toBeGreaterThan(7)
  expect(server.length).toBe(4)
  const named = [...engine, ...server].sort()
  expect(Object.keys(TEXT).sort()).toEqual(named)
  expect(GROUPS.flatMap((g) => g.keys).sort()).toEqual(named)
})
test("what can be emptied says what is lost", () => {
  for (const [key, t] of Object.entries(TEXT)) if (key !== "experts-kept") expect(t.lost.length).toBeGreaterThan(40)
})
test("a cache without words is still shown", () => {
  expect(grouped([row("new-one"), row("chats-ram")]).map((g) => [g.title, g.rows.map((r) => r.key)])).toEqual([["Conversations", ["chats-ram"]], ["Other", ["new-one"]]])
  expect(textOf("new-one").label).toBe("new-one")
})
test("the figures of a row", () => {
  expect(figures(row("ngram-rows", { entries: 10, most: 100, hits: 9, asked: 12, filling_s: 125 }))).toEqual(["10 of 100 rows", "75% of 12 lookups found here in 2 min"])
  expect(figures(row("chats-ssd", { entries: 1, oldest_s: 7300 }))).toEqual(["1 conversation", "oldest not used for 2 h 1 min"])
  expect(figures(row("pictures", { entries: 0, hits: 0, asked: 0, oldest_s: 5 }))).toEqual(["0 pictures"])
  expect(figures(row("expert-profile", { entries: 9780, most: 24576 }))).toEqual(["9,780 of 24,576 experts on the cards"])
  expect(sizeOf(row("a", { bytes: 1024 ** 3, room: 4 * 1024 ** 3 }))).toBe("1.0 GiB of 4.0 GiB")
  expect(sizeOf(row("a", { bytes: 1024 ** 3, room: 1024 ** 3 }))).toBe("1.0 GiB")
})
test("the reason comes before the state", () => {
  expect(noteOf(row("gpu-programs", { why: "Unload the model first." }))).toBe("Unload the model first.")
  expect([noteOf(row("expert-profile", { note: "shipped" })), noteOf(row("expert-profile", { note: "learned" }))]).toEqual(["As the model came, nothing learned yet", "Learned from use"])
})
test("a bar for each place, the largest cache first, and what else is there", () => {
  const d: CachesResponse = { engine: "up", caches: [row("a", { bytes: 10 }), row("b", { bytes: 30 }), row("c"), row("d", { place: "vram", bytes: 5 })], places: { ram: { total: 100, used: 60 }, ssd: { total: 50, used: 1 } } }
  expect(lanes(d).map((l) => [l.place, l.total, l.caches, l.other, l.rows.map((r) => r.key)])).toEqual([["vram", 5, 5, 0, ["d"]], ["ram", 100, 40, 20, ["b", "a"]], ["ssd", 50, 0, 1, []]])
})
