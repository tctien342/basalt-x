import { describe, expect, it, test } from "bun:test"

import type { DreamRun, InboxItem, NotesOverview } from "@/api/types"
import { toOwn } from "@/features/train/domain"
import {
  changes, curated, dreamLine, dreamStage, editBody, fieldsOf, marks, moveSel, nextWindow, noteNum, notesPath, orbit, places, projectBody, runEpoch, searchGroups, snippet, wordDiff,
} from "../model"

test("a path keeps the filters and encodes the project", () => {
  expect(notesPath("quizlm", 4)).toBe("/notes/quizlm/4")
  expect(notesPath("a/b c", null, { kind: "mistake", tag: "git", q: "x y" })).toBe("/notes/a%2Fb%20c?q=x+y&kind=mistake&tag=git")
  expect(notesPath("inbox", noteNum("inbox#7"))).toBe("/notes/inbox/7")
  expect(noteNum("mistakes#x")).toBeNull()
})

test("the column lists global, general, the projects by name, then the views with their counts", () => {
  const ov: NotesOverview = {
    stats: { live: 6, deleted: 1, inbox: { processing: 1, rejected: 2 }, categories: [{ slug: "global", live: 1 }, { slug: "zed", live: 2 }, { slug: "general", live: 3 }, { slug: "alpha", live: 0, about: "a", aliases: ["al"] }] },
    kinds: { mistake: 4 },
  }
  const p = places(ov)
  expect(p.map((x) => [x.key, x.count])).toEqual([["global", 1], ["general", 3], ["alpha", 0], ["zed", 2], ["inbox", 3], ["all:mistake", 4], ["all", 6], ["deleted", 1]])
  expect(p[2].title).toBe("a\nAlso: al")
})

test("search words are literal, and matches by meaning come last", () => {
  expect(marks("a.*(b) a.*( c", "a.*(")).toEqual(["", "a.*(", "b) ", "a.*(", " c"])
  expect(marks("aXb a.b", "a.b")).toEqual(["aXb ", "a.b", ""])
  expect(marks("plain", "p")).toEqual(["plain"])
  expect(snippet(`${"x".repeat(100)}\nssh here`, "ssh")).toStartWith("…")
  const rows = [{ note: 1, category: "zed", title: "ssh" }, { note: 2, category: "global", text: "use SSH" }, { note: 3, category: "zed", title: "other" }]
  expect(searchGroups(rows, "ssh", ["global", "zed"]).map((g) => [g.label, g.rows.map((r) => r.note), g.related])).toEqual([["Global", [2], false], ["Zed", [1], false], ["Related by meaning", [3], true]])
})

test("j and k stop at the ends", () => {
  expect([moveSel([5, 4, 3], 5, 1), moveSel([5, 4, 3], 3, 1), moveSel([5, 4, 3], null, -1), moveSel([], 1, 1)]).toEqual([4, 3, 3, null])
})

test("an edit sends only what changed, and [] clears the tags", () => {
  const before = fieldsOf({ title: "t", category: "quizlm", kind: "fact", tags: ["testing"], text: "x" }, { category: "", kind: "fact" })
  expect(editBody("quizlm#2", before, { ...before, title: " t " })).toBeNull()
  expect(editBody("quizlm#2", before, { ...before, tags: ["", "", ""] })).toEqual({ id: "quizlm#2", tags: [] })
  expect(editBody("quizlm#2", before, { ...before, tags: ["#Git, testing", "git", ""], text: "y" })).toEqual({ id: "quizlm#2", tags: ["git", "testing"], text: "y" })
})

test("a project save sends the changed line or aliases", () => {
  const before = { about: "old", aliases: ["mai-tools"] }
  expect(projectBody("quizlm", before, "old ", "mai-tools")).toBeNull()
  expect(projectBody("quizlm", before, "old", " Mai-Tools quiz,")).toEqual({ category: "quizlm", aliases: ["mai-tools", "quiz"] })
  expect(projectBody("quizlm", before, "", "mai-tools")).toEqual({ category: "quizlm", about: "" })
})

test("history shows only the changed fields, in words", () => {
  expect(changes({ title: "a", text: "same", tags: [] }, { title: "b", text: "same", tags: ["git"] })).toEqual([
    { field: "Title", before: "a", after: "b" }, { field: "Tags", before: "", after: "git" }])
})

test("the curator's version marks what differs from what the agent wrote", () => {
  const raw: InboxItem = { category: "ops", title: "key", text: "x", kind: "fact", tags: ["a"] }
  expect(curated(raw)).toBeNull()
  const made = curated({ ...raw, revised: { category: "ops", title: "Rotated key", text: "x", kind: "pref", tags: ["a"] } })!
  expect([...made.changed]).toEqual(["title", "kind"])
  expect(made.version.title).toBe("Rotated key")
})

test("the next dream start is on the dream's clock", () => {
  const at = (s: string) => Date.parse(s)
  expect(nextWindow("01:00-06:00", "Asia/Ho_Chi_Minh", at("2026-12-16T17:30:00Z"))).toBe(at("2026-12-16T18:00:00Z"))
  expect(nextWindow("23:00-04:00", "UTC", at("2026-12-31T23:59:00Z"))).toBe(at("2027-01-01T23:00:00Z"))
  expect(nextWindow("02:00-05:00", "America/New_York", at("2026-07-01T00:00:00Z"))).toBe(at("2026-07-01T06:00:00Z"))
  expect(nextWindow("01:00-06:00", "Not/AZone", 0)).toBeNull()
  expect(nextWindow("25:00-06:00", "UTC", 0)).toBeNull()
})

test("the page line says when the dream ran and what it did", () => {
  const run: DreamRun = { run: "20261216T031200Z", applied: { edit: 3, merge: 2 } }
  const d = { active: false, window: "01:00-06:00", tz: "Asia/Ho_Chi_Minh" }
  const now = runEpoch(run.run)! * 1000 + 3_600_000
  expect(dreamLine(d, run, now)).toBe(`Tidied 1 h ago: 5 changes · next ${toOwn("01:00", d.tz)}`)
  expect(dreamLine(d, null, now)).toStartWith("No dream run yet")
  expect(dreamLine({ active: true, step: "category infra" }, run, now)).toBe("Dream running: category infra")
})

test("a running dream is at one of five stages", () => {
  expect(["taxonomy", "duplicates", "category infra", "tags", "global 2"].map((s) => dreamStage(s).at)).toEqual([0, 1, 2, 3, 4])
  expect(dreamStage("category infra (paused, a request is running)")).toEqual({ at: 2, detail: "Infra", paused: true })
  expect(dreamStage(null)).toEqual({ at: -1, detail: "", paused: false })
})

describe("beside a note", () => {
  const shown = (a: string, b: string) => wordDiff(a, b).map((p) => ({ same: p.text, gone: `[-${p.text}]`, new: `[+${p.text}]` })[p.was]).join("")
  it("cuts a change into the words that stayed, went and came", () => {
    expect(shown("one old word", "one new word")).toBe("one [-old][+new] word")
    expect(shown("a b c d", "a x y d")).toBe("a [-b c][+x y] d")
    expect(shown("same", "same")).toBe("same")
    expect(shown("", "all new")).toBe("[+all new]")
    for (const [a, b] of [["x  y\nz", "x y z q"], ["the end", ""], ["a a b a", "a b a a"]]) {
      const parts = wordDiff(a, b)
      expect(parts.filter((p) => p.was !== "new").map((p) => p.text).join("")).toBe(a)
      expect(parts.filter((p) => p.was !== "gone").map((p) => p.text).join("")).toBe(b)
    }
  })
  it("puts the nearest next to the note and the others further out", () => {
    const r = orbit([0.86, 0.84, 0.79]).map((p) => Math.round(p.r))
    expect(r).toEqual([36, 53, 96])
    expect(orbit([0.8]).map((p) => p.r)).toEqual([36])
    expect(orbit([])).toEqual([])
  })
})
