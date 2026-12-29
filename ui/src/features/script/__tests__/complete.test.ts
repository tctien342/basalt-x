import { expect, test } from "bun:test"

import { MD, treeOf, type Entry } from "@/features/models/skillDraft"
import { commandOf, offers, type Around } from "../complete"

const around: Around = { run: "net", files: ["scripts/a.py", "scripts/common.py", "scripts/run.sh", "references/format.md"].map((path) => ({ path, text: "" })) }
const labels = (path: string, line: string, of = around) => offers(path, line, of)?.options.map((o) => o.label) ?? []

test("an import offers what lies beside the script and what its run has installed", () => {
  const got = labels("scripts/a.py", "import com")
  expect(got.slice(0, 2)).toEqual(["common", "numpy"])
  expect(got).toContain("requests")
  expect(labels("scripts/a.py", "from ", { ...around, run: "sandbox" })).not.toContain("requests")
  expect(offers("scripts/a.py", "import os, js", around)!.from).toBe(11)
  expect(labels("scripts/a.py", "x = 1")).toEqual([])
})
test("files are offered in quotes, commands in SKILL.md and in a shell script", () => {
  expect(labels("scripts/a.py", 'open("ref')).toEqual(["scripts/common.py", "scripts/run.sh", "references/format.md"])
  expect(labels(MD, "Run `py")).toContain("python scripts/a.py")
  expect(labels(MD, "read references/f")).toEqual(around.files.map((f) => f.path))
  expect(labels(MD, "plain words")).toEqual([])
  expect(labels(MD, "## W")).toContain("## When to use it")
  expect(labels("scripts/run.sh", "x | j")).toContain("jq")
  expect([commandOf("a b.py"), commandOf("notes.md"), commandOf("x.ts")]).toEqual(["python 'a b.py'", "", "bun x.ts"])
})
test("the files stand as folders, SKILL.md first", () => {
  const names = (list: Entry[]): unknown[] => list.map((e) => (e.inside ? [e.name, names(e.inside)] : e.name))
  expect(names(treeOf(["a.txt", "scripts/z.py", "scripts/lib/b.py", MD, "refs/x.md"]))).toEqual([MD, ["refs", ["x.md"]], ["scripts", [["lib", ["b.py"]], "z.py"]], "a.txt"])
})
