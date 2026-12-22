/**
 * Port of serve/tests/test_web_notes.cjs — the pure-function half: routing,
 * the keyboard cascade, highlight/snippet text rules (evil strings), staleness,
 * relative time, selection movement, grouping, labels, the dream schedule and
 * run lines, the inbox diff, and revision diffs. Every assertion of the .cjs
 * suite that touches a pure function is kept here.
 */
import { describe, expect, it } from "bun:test"

import type { DreamRun, DreamState, InboxItem, NoteSummary, NotesOverview } from "@/api/types"
import {
  catLabel,
  chipText,
  counts,
  dreamLabel,
  emptyText,
  groupResults,
  highlightSegments,
  inboxBadge,
  inboxChanges,
  inboxCount,
  inboxOpen,
  inboxStatusText,
  isStale,
  keyAction,
  moveSel,
  nextWindow,
  noteNum,
  parseRoute,
  railOrder,
  relTime,
  revDiff,
  routeHash,
  runLine,
  runTime,
  size,
  snippet,
  splitResults,
  stepBits,
  STEP_MARK,
  total,
  when,
  windowLabel,
  type KeyContext,
  type KeyEventLike,
} from "../notesModel"

const EVIL = "<img src=x onerror=alert(1)>"
const SCRIPT = "<script>alert(1)</script>"
const NOW = 1.8e9
const DAY = 86400
const T = (s: string) => Date.parse(s)

const note = (over: Partial<NoteSummary> = {}): NoteSummary => ({
  id: "mistakes#7",
  note: 7,
  category: "mistakes",
  title: EVIL,
  kind: "mistake",
  text: EVIL,
  created: NOW - 100,
  updated: NOW - 60,
  hits: 3,
  deleted: null,
  replaced_by: null,
  revs: 2,
  near: null,
  ...over,
})

const base: KeyContext = {
  tab: "notes",
  drawer: false,
  typing: false,
  chat: false,
  editing: false,
  q: "",
  searchFocus: false,
  canEdit: true,
  narrow: false,
  open: false,
}
const K = (key: string, c: Partial<KeyContext> = {}, ev: Partial<KeyEventLike> = {}) =>
  keyAction({ key, ...ev }, { ...base, ...c })

const shape = (segs: { text: string; mark: boolean }[]) =>
  segs.map((s) => (s.mark ? `[${s.text}]` : s.text))
const hl = (text: string, q: string) => highlightSegments(text, q)

/* ---- routing ---- */

describe("parseRoute / routeHash", () => {
  it("parses the vanilla table", () => {
    const table: [string, { cat: string; id: number | null }][] = [
      ["#notes", { cat: "", id: null }],
      ["", { cat: "", id: null }],
      ["#notes/mistakes", { cat: "mistakes", id: null }],
      ["#notes/mistakes/3", { cat: "mistakes", id: 3 }],
      ["#notes/all", { cat: "all", id: null }],
      ["#notes/deleted/12", { cat: "deleted", id: 12 }],
      ["#/notes/infra/5", { cat: "infra", id: 5 }],
      ["#notes/a%2Fb%20c/9", { cat: "a/b c", id: 9 }],
      ["#notes/mistakes/x", { cat: "mistakes", id: null }],
      ["#notes/mistakes/0", { cat: "mistakes", id: null }],
      ["#notes/%E0%A4%A", { cat: "%E0%A4%A", id: null }],
      ["#monitor", { cat: "", id: null }],
    ]
    for (const [hash, want] of table) expect(parseRoute(hash)).toEqual(want)
  })

  it("builds hashes and round-trips", () => {
    expect(routeHash("", null)).toBe("#notes")
    expect(routeHash("mistakes", null)).toBe("#notes/mistakes")
    expect(routeHash("mistakes", 3)).toBe("#notes/mistakes/3")
    expect(routeHash("mistakes", "mistakes#3")).toBe("#notes/mistakes/3")
    expect(routeHash("all", 4)).toBe("#notes/all/4")
    expect(routeHash("deleted", null)).toBe("#notes/deleted")
    for (const [cat, id] of [
      ["a/b c", 9],
      ["é#?&", 1],
      ["all", 2],
      ["deleted", 3],
      ["x", null],
      ["", null],
    ] as [string, number | null][]) {
      const r = parseRoute(routeHash(cat, id))
      expect(r.cat).toBe(cat)
      expect(r.id).toBe(id)
    }
  })

  it("noteNum reads the number of a display id", () => {
    expect(noteNum("mistakes#7")).toBe(7)
    expect(noteNum("inbox#2")).toBe(2)
    expect(noteNum("x")).toBe(null)
    expect(noteNum(null)).toBe(null)
  })
})

/* ---- keyboard ---- */

describe("keyAction", () => {
  it("maps the plain keys", () => {
    expect(K("/")).toBe("focus-search")
    expect(K("j")).toBe("next")
    expect(K("k")).toBe("prev")
    expect(K("e")).toBe("edit")
    expect(K("n")).toBe("new")
    expect(K("e", { canEdit: false })).toBe(null)
    expect(K("x")).toBe(null)
  })

  it("stays quiet while typing, on other tabs, in chat, in the drawer, with modifiers", () => {
    for (const key of ["/", "j", "k", "e", "n"]) {
      expect(K(key, { typing: true })).toBe(null)
      expect(K(key, { tab: "monitor" })).toBe(null)
      expect(K(key, { chat: true })).toBe(null)
      expect(K(key, { drawer: true })).toBe(null)
      expect(K(key, {}, { ctrlKey: true })).toBe(null)
      expect(K(key, {}, { metaKey: true })).toBe(null)
      expect(K(key, {}, { altKey: true })).toBe(null)
      expect(K(key, {}, { defaultPrevented: true })).toBe(null)
    }
    expect(K("j", { editing: true })).toBe(null)
    expect(K("/", { editing: true })).toBe("focus-search")
  })

  it("cascades Escape: drawer, editor, search, narrow back", () => {
    expect(K("Escape", { drawer: true, editing: true, q: "x", narrow: true, open: true })).toBe("close-drawer")
    expect(K("Escape", { editing: true, q: "x", narrow: true, open: true })).toBe("cancel-edit")
    expect(K("Escape", { q: "x", narrow: true, open: true })).toBe("clear-search")
    expect(K("Escape", { searchFocus: true, typing: true })).toBe("clear-search")
    expect(K("Escape", { narrow: true, open: true })).toBe("back")
    expect(K("Escape", { narrow: false, open: true })).toBe(null)
    expect(K("Escape", { typing: true, editing: true })).toBe("cancel-edit")
    expect(K("Escape", { drawer: true, typing: true })).toBe("close-drawer")
    expect(K("Escape", { tab: "overview", drawer: true })).toBe(null)
    expect(K("Escape", { chat: true, editing: true })).toBe(null)
  })

  it("saves with Ctrl/Cmd+Enter, also while typing", () => {
    expect(K("Enter", { editing: true, typing: true }, { ctrlKey: true })).toBe("save")
    expect(K("Enter", { editing: true, typing: true }, { metaKey: true })).toBe("save")
    expect(K("Enter", { editing: false }, { ctrlKey: true })).toBe(null)
    expect(K("Enter", { editing: true })).toBe(null)
    expect(K("Enter", { editing: true, drawer: true }, { ctrlKey: true })).toBe(null)
  })
})

/* ---- highlight / snippet ---- */

describe("highlightSegments", () => {
  it("marks every query word, case-insensitive, in order", () => {
    expect(shape(hl("Nested ssh quoting", "SSH"))).toEqual(["Nested ", "[ssh]", " quoting"])
    expect(shape(hl("a ssh b ssh", "ssh"))).toEqual(["a ", "[ssh]", " b ", "[ssh]"])
    expect(shape(hl("hello world", "wor hello"))).toEqual(["[hello]", " ", "[wor]", "ld"])
    expect(hl("plain", "")).toEqual([{ text: "plain", mark: false }])
    expect(hl("plain", "x").filter((s) => s.mark)).toEqual([])
  })

  it("treats regex characters literally", () => {
    expect(shape(hl("a.*(b) a.*( c", "a.*("))).toEqual(["[a.*(]", "b) ", "[a.*(]", " c"])
    expect(shape(hl("aXb a.b", "a.b"))).toEqual(["aXb ", "[a.b]"])
  })

  it("keeps evil strings as text — marks are the only elements", () => {
    for (const [text, q] of [
      [SCRIPT, "script"],
      [EVIL, "img"],
      [`${SCRIPT} ${EVIL}`, EVIL],
      [`x ${SCRIPT}`, SCRIPT],
      ["a.*( [ \\ ^ $ | ? + {", "a.*( [ \\ ^ $ | ? + {"],
      [EVIL, "\\"],
    ] as [string, string][]) {
      const segs = hl(text, q)
      expect(segs.map((s) => s.text).join("")).toBe(text)
      // every marked segment is exactly a query word; the rest is untouched text
      const words = new Set(q.toLowerCase().split(/\s+/).filter((w) => w.length >= 2))
      expect(segs.filter((s) => s.mark).every((s) => words.has(s.text.toLowerCase()))).toBe(true)
    }
  })
})

describe("snippet", () => {
  it("windows around the first match", () => {
    expect(snippet("short text with ssh", "ssh")).toBe("short text with ssh")
    const long = snippet("x".repeat(100) + " ssh here", "ssh")
    expect(long.startsWith("…")).toBe(true)
    expect(long).toContain("ssh here")
    expect(snippet("a\n\nb", "")).toBe("a b")
  })
})

/* ---- staleness / time / selection ---- */

describe("isStale / relTime / moveSel", () => {
  it("isStale: unused for 14+ days, live only", () => {
    expect(isStale({ hits: 0, created: NOW - 15 * DAY, deleted: null }, NOW)).toBe(true)
    expect(isStale({ hits: 0, created: NOW - 13 * DAY, deleted: null }, NOW)).toBe(false)
    expect(isStale({ hits: 1, created: NOW - 99 * DAY, deleted: null }, NOW)).toBe(false)
    expect(isStale({ hits: 0, created: NOW - 99 * DAY, deleted: NOW - 1 }, NOW)).toBe(false)
    expect(isStale({ hits: 0, created: NOW - 14 * DAY - 1, deleted: null }, NOW)).toBe(true)
    expect(isStale(null, NOW)).toBe(false)
  })

  it("relTime buckets", () => {
    const table: [number | null, string][] = [
      [NOW - 5, "just now"],
      [NOW - 120, "2m ago"],
      [NOW - 7200, "2h ago"],
      [NOW - 3 * DAY, "3d ago"],
      [NOW - 65 * DAY, "2mo ago"],
      [NOW - 800 * DAY, "2y ago"],
      [NOW + 50, "just now"],
      [null, "-"],
    ]
    for (const [sec, want] of table) expect(relTime(sec, NOW)).toBe(want)
  })

  it("moveSel walks the ids and stops at the ends", () => {
    const ids = [5, 4, 3]
    expect(moveSel(ids, 5, 1)).toBe(4)
    expect(moveSel(ids, 4, -1)).toBe(5)
    expect(moveSel(ids, 3, 1)).toBe(3)
    expect(moveSel(ids, 5, -1)).toBe(5)
    expect(moveSel(ids, null, 1)).toBe(5)
    expect(moveSel(ids, 99, -1)).toBe(3)
    expect(moveSel([], 1, 1)).toBe(null)
    expect(moveSel(null, 1, 1)).toBe(null)
  })
})

/* ---- grouping / labels / rail ---- */

describe("groupResults / splitResults / labels", () => {
  const rows = [
    { id: "a#1", category: "projects" },
    { id: "b#2", category: "mistakes" },
    { id: "c#3", category: "zeta" },
    { id: "d#4", category: "projects" },
    { id: "e#5", category: "global" },
    { id: "f#6", category: "alpha" },
  ] as NoteSummary[]

  it("groups by rail order, then the rest by slug, relevance kept", () => {
    expect(
      groupResults(rows, ["global", "mistakes", "projects"]).map((g) => [
        g.cat,
        g.rows.map((r) => r.id!.slice(0, 1)),
      ]),
    ).toEqual([
      ["global", ["e"]],
      ["mistakes", ["b"]],
      ["projects", ["a", "d"]],
      ["alpha", ["f"]],
      ["zeta", ["c"]],
    ])
    expect(groupResults([], ["global"])).toEqual([])
  })

  it("splitResults: literal query-word matches vs related", () => {
    const sp = splitResults(
      [
        { id: "a#1", title: "Nested SSH", text: "x" },
        { id: "b#2", title: "t", text: "use ssh keys" },
        { id: "c#3", title: "other", text: "none" },
        { id: "d#4", title: "a.*(", text: "b" },
      ] as NoteSummary[],
      "ssh",
    )
    expect(sp.literal.map((r) => r.id)).toEqual(["a#1", "b#2"])
    expect(sp.related.map((r) => r.id)).toEqual(["c#3", "d#4"])
    expect(splitResults([{ id: "a#1", title: "x", text: "y" }] as NoteSummary[], "a").literal.map((r) => r.id)).toEqual(["a#1"])
    expect(
      splitResults(
        [{ id: "a#1", title: "x", text: "y" }, { id: "b#2", title: "a.*(", text: "" }] as NoteSummary[],
        "a.*(",
      ).related.length,
    ).toBe(1)
  })

  it("catLabel capitalizes; all/deleted/inbox are named", () => {
    for (const [c, want] of [
      ["global", "Global"],
      ["mistakes", "Mistakes"],
      ["infra", "Infra"],
      ["projects", "Projects"],
      ["all", "All notes"],
      ["deleted", "Deleted"],
      ["inbox", "Inbox"],
      ["éa", "Éa"],
      ["", ""],
    ] as [string, string][])
      expect(catLabel(c)).toBe(want)
  })

  it("railOrder: global, mistakes, the others by slug", () => {
    const ov = {
      stats: { categories: [{ slug: "zed" }, { slug: "global" }, { slug: "mistakes" }, { slug: "infra" }] },
    } as NotesOverview
    expect(railOrder(ov)).toEqual(["global", "mistakes", "infra", "zed"])
    expect(railOrder(null)).toEqual(["global", "mistakes"])
  })

  it("emptyText says what to do", () => {
    expect(emptyText("mistakes", "")).toBe(
      "No notes in Mistakes yet. The model saves notes with internal_take_notes; press n to add one.",
    )
    expect(emptyText("deleted", "")).toBe("Nothing deleted.")
    expect(emptyText("all", "")).toBe(
      "No notes yet. The model saves notes with internal_take_notes; press n to add one.",
    )
    expect(emptyText("x", "zz")).toBe("No notes match “zz”.")
    expect(emptyText("inbox", "")).toBe("Nothing in the inbox: no note is waiting for review.")
  })
})

/* ---- dream schedule ---- */

describe("nextWindow / windowLabel / chipText / dreamLabel", () => {
  it("finds the next window start in the zone, across midnight and year ends", () => {
    expect(nextWindow("01:00-06:00", "UTC", T("2026-12-16T00:30:00Z"))).toBe(T("2026-12-16T01:00:00Z"))
    expect(nextWindow("01:00-06:00", "UTC", T("2026-12-16T01:00:00Z"))).toBe(T("2026-12-17T01:00:00Z"))
    expect(nextWindow("23:00-04:00", "UTC", T("2026-12-16T23:30:00Z"))).toBe(T("2026-12-17T23:00:00Z"))
    expect(nextWindow("23:00-04:00", "UTC", T("2026-12-31T23:59:00Z"))).toBe(T("2027-01-01T23:00:00Z"))
    expect(nextWindow("00:15-03:00", "UTC", T("2026-12-31T23:50:00Z"))).toBe(T("2027-01-01T00:15:00Z"))
    expect(nextWindow("01:00-06:00", "Asia/Ho_Chi_Minh", T("2026-12-16T17:30:00Z"))).toBe(T("2026-12-16T18:00:00Z"))
    expect(nextWindow("01:00-06:00", "Asia/Ho_Chi_Minh", T("2026-12-16T18:30:00Z"))).toBe(T("2026-12-17T18:00:00Z"))
    expect(nextWindow("02:00-05:00", "America/New_York", T("2026-07-01T00:00:00Z"))).toBe(T("2026-07-01T06:00:00Z"))
    expect(nextWindow("02:30-05:00", "America/New_York", T("2026-03-07T12:00:00Z"))).toBe(T("2026-03-08T06:30:00Z"))
    expect(nextWindow("01:00-06:00", "Not/AZone", T("2026-12-16T00:00:00Z"))).toBe(null)
    expect(nextWindow("garbage", "UTC", T("2026-12-16T00:00:00Z"))).toBe(null)
    expect(nextWindow("25:00-06:00", "UTC", 1)).toBe(null)
    expect(nextWindow(null, "UTC", 1)).toBe(null)
    expect(nextWindow("01:00-06:00", "", T("2026-12-16T00:00:00Z"))!).toBeGreaterThan(T("2026-12-16T00:00:00Z"))
  })

  it("windowLabel is the DREAM's wall clock with Intl's short zone name", () => {
    const vnow = T("2026-12-16T00:30:00Z")
    expect(windowLabel("01:00-06:00", "Asia/Ho_Chi_Minh", vnow)).toBe("01:00 GMT+7")
    expect(windowLabel("23:30-04:00", "America/New_York", T("2026-07-01T00:00:00Z"))).toBe("23:30 EDT")
    expect(windowLabel("00:00-04:00", "UTC", vnow)).toBe("00:00 UTC")
    expect(windowLabel("01:00-06:00", "Not/AZone", vnow)).toBe(null)
    expect(windowLabel("x", "UTC", vnow)).toBe(null)
  })

  it("chipText composes idle/running/last-run", () => {
    const idle = { active: false, window: "01:00-06:00", tz: "UTC", idle_min: 20 } as DreamState
    expect(chipText(idle, null, T("2026-12-16T00:30:00Z"))).toBe("Dream idle · next 01:00 UTC")
    const vnow = T("2026-12-16T00:30:00Z")
    expect(chipText({ ...idle, tz: "Asia/Ho_Chi_Minh" }, null, vnow)).toBe("Dream idle · next 01:00 GMT+7")
    expect(chipText({ ...idle, tz: "Not/AZone" }, null, 1)).toBe("Dream idle · window 01:00-06:00 Not/AZone")
    expect(chipText({ active: true, step: "category infra" } as DreamState, { applied: { edit: 3 } } as DreamRun, 1)).toBe(
      "Dream running · category infra · last: 3 ops",
    )
    expect(chipText(idle, { applied: { edit: 2, merge: 1 } } as DreamRun, 1).endsWith("· last: 3 ops")).toBe(true)
    expect(chipText(idle, { cancelled: true, applied: {} } as DreamRun, 1).endsWith("· last: cancelled")).toBe(true)
    expect(
      chipText(idle, { nothing: "all categories are small", applied: {} } as DreamRun, 1).endsWith(
        "· last: nothing to tidy",
      ),
    ).toBe(true)
    expect(chipText(null, null, 1)).toBe("")
  })

  it("dreamLabel describes the state line", () => {
    const idle = { active: false, window: "01:00-06:00", tz: "Asia/Ho_Chi_Minh", idle_min: 20 } as DreamState
    const vnow = T("2026-12-16T00:30:00Z")
    expect(dreamLabel(idle, vnow).startsWith("idle · next 01:00 GMT+7 · window 01:00-06:00 Asia/Ho_Chi_Minh")).toBe(
      true,
    )
    expect(dreamLabel(null)).toBe("not configured")
    expect(dreamLabel({ active: true, step: "x", started: NOW } as DreamState, NOW * 1000)).toContain("running · x")
  })
})

/* ---- dream runs ---- */

const run: DreamRun = {
  run: "20261216T031200Z",
  done: ["category x"],
  skipped: [],
  applied: { edit: 3, merge: 2 },
  refused: { delete: 1 },
  cancelled: true,
  notes_before: 40,
  notes_after: 35,
  global_before: 1800,
  global_after: 1500,
  seconds: 12.5,
  undone: false,
}
const runNew: DreamRun = {
  ...run,
  run: "20261217T031200Z",
  cancelled: false,
  calls: 6,
  tokens_in: 5200,
  tokens_out: 900,
  steps: [
    { name: "taxonomy", status: "done", why: null, calls: 1, tokens_in: 800, tokens_out: 120, ms: 4200, applied: { rename: 1 }, refused: {} },
    { name: "duplicates", status: "skipped", why: "fewer than 8 notes", calls: 0, tokens_in: 0, tokens_out: 0, ms: 2, applied: {}, refused: {} },
    { name: "category " + EVIL, status: "failed", why: EVIL, calls: 2, tokens_in: 100, tokens_out: 5, ms: 900, applied: {}, refused: { edit: 1 } },
    { name: "mistakes", status: "cancelled", why: null, calls: 1, tokens_in: 1, tokens_out: 1, ms: 10, applied: { edit: 2 }, refused: {} },
    { name: "global 1800", status: "done", why: null, calls: 2, tokens_in: 3000, tokens_out: 700, ms: 7000, applied: { edit: 3, merge: 2 }, refused: {} },
  ],
}

describe("run lines and steps", () => {
  it("runLine: older runs lack steps and calls", () => {
    expect(runLine(run).slice(16)).toBe(" · applied 5 · refused 1 · notes 40 → 35 · global 1800 → 1500 tok")
  })

  it("runLine: full newer runs", () => {
    const line = runLine(runNew)
    expect(
      line.includes("steps 4/5 · 6 calls · tokens 5200/900 · applied 5 · refused 1 · notes 40 → 35 · global 1800 → 1500 tok"),
    ).toBe(true)
  })

  it("runLine: nothing to tidy", () => {
    const nothing = runLine({
      run: "20261218T031200Z",
      steps: [{ name: "taxonomy", status: "skipped" }],
      calls: 0,
      tokens_in: 0,
      tokens_out: 0,
      applied: {},
      refused: {},
      nothing: "too few notes",
    })
    expect(nothing).toContain("steps 0/1")
    expect(nothing).toContain("Nothing to tidy: too few notes")
    expect(nothing).not.toContain("applied")
  })

  it("runTime parses the UTC run id", () => {
    expect(runTime("20261216T031200Z").slice(0, 4)).toBe("2026")
    expect(runTime(EVIL)).toBe(EVIL)
  })

  it("STEP_MARK + counts + stepBits carry word and glyph", () => {
    expect(STEP_MARK).toEqual({ done: "✓ done", skipped: "– skipped", cancelled: "■ cancelled", failed: "✕ failed" })
    expect(counts({ edit: 3, merge: 0 })).toBe("edit 3")
    expect(counts(null)).toBe("")
    expect(total({ edit: 2, merge: 1 })).toBe(3)
    expect(stepBits(runNew.steps![0])).toEqual(["1 call", "tokens 800/120", "4.2 s", "applied rename 1"])
    expect(stepBits(runNew.steps![1])).toEqual(["fewer than 8 notes", "2 ms"])
    expect(stepBits(runNew.steps![2])).toEqual([EVIL, "2 calls", "tokens 100/5", "900 ms", "refused edit 1"])
    expect(stepBits(runNew.steps![4])).toContain("applied edit 3, merge 2")
  })
})

/* ---- inbox ---- */

const inboxItem = (over: Partial<InboxItem> = {}): InboxItem => ({
  id: "inbox#7",
  category: "ops",
  title: "deploy key",
  text: EVIL,
  kind: "fact",
  replaces: null,
  alias: "qwen4-base",
  conv: "conv-1",
  created: NOW - 30,
  status: "processing",
  note: null,
  reason: null,
  revised: null,
  batch: null,
  tries: 1,
  tried: NOW - 20,
  at: null,
  ...over,
})

describe("inbox model", () => {
  it("inboxChanges lists every changed field", () => {
    expect(inboxChanges(inboxItem())).toEqual([])
    expect(inboxChanges(inboxItem({ revised: { category: "ops", title: "new title", text: EVIL, kind: "fact" } }))).toEqual([
      { field: "title", raw: "deploy key", final: "new title" },
    ])
    expect(
      inboxChanges(inboxItem({ revised: { category: "infra", title: "deploy key", text: EVIL, kind: "pref" } })).map(
        (c) => c.field,
      ),
    ).toEqual(["category", "kind"])
  })

  it("badges, open and status text", () => {
    expect(inboxBadge("processing")).toBe("accent")
    expect(inboxBadge("rejected")).toBe("err")
    expect(inboxBadge("accepted")).toBe("ok")
    expect(inboxBadge("merged")).toBe("ok")
    expect(inboxOpen(inboxItem())).toBe(true)
    expect(inboxOpen(inboxItem({ status: "accepted" }))).toBe(false)
    expect(inboxOpen(null)).toBe(false)
    expect(inboxStatusText("processing")).toBe("processing")
    expect(inboxStatusText("merged")).toBe("merged")
    expect(inboxStatusText("weird")).toBe("weird")
  })

  it("inboxCount: processing + rejected", () => {
    expect(inboxCount({ stats: {} })).toBe(0)
    expect(inboxCount({ stats: { inbox: { processing: 2, rejected: 1 } } })).toBe(3)
    expect(inboxCount(null)).toBe(0)
  })
})

/* ---- revisions / formatting ---- */

describe("revDiff / when / size", () => {
  it("revDiff shows only the changed fields, del before add", () => {
    expect(
      revDiff({ before: { title: EVIL, text: "same" }, after: { title: "ok", text: "same" } }),
    ).toEqual([
      { kind: "del", text: `title: ${EVIL}` },
      { kind: "add", text: "title: ok" },
    ])
    expect(revDiff({ before: null, after: { text: EVIL } })).toEqual([{ kind: "add", text: `text: ${EVIL}` }])
    expect(revDiff({ before: { replaced_by: null }, after: { replaced_by: "x#9" } })).toEqual([
      { kind: "add", text: "replaced_by: x#9" },
    ])
    expect(revDiff({})).toEqual([])
  })

  it("when/size format like the vanilla console", () => {
    expect(when(null)).toBe("-")
    expect(when(0)).toMatch(/^\d{4}-\d{2}-\d{2} \d{2}:\d{2}$/)
    expect(size(null)).toBe("-")
    expect(size(512)).toBe("512 B")
    expect(size(20480)).toBe("20.0 KiB")
    expect(size(5 * 1048576)).toBe("5.0 MiB")
  })
})