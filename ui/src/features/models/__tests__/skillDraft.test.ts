import { describe, expect, it } from "bun:test"

import { bodyOf, draftOf, hasSkill, pathError, problems, sameDraft, template, tryBody, withSkill, type OwnSkill } from "../skillDraft"

const own: OwnSkill = { id: "report", name: "report", description: "Use it.", body: "text\n", texts: { "b.txt": "2", "a.py": "1" }, rev: 3, run: "system", timeout_s: 30, memory_mib: null, cpus: 1.5 }

describe("an own skill", () => {
  it("goes into the editor and back unchanged", () => {
    const d = draftOf(own)
    expect(d.files.map((f) => f.path)).toEqual(["a.py", "b.txt"])
    expect(bodyOf(d)).toEqual({ name: "report", description: "Use it.", body: "text\n", files: { "a.py": "1", "b.txt": "2" }, run: "system", env: [], async: false, timeout_s: 30, memory_mib: null, cpus: 1.5 })
    expect(tryBody(d, "ls")).toMatchObject({ command: "ls", run: "system" })
    expect(sameDraft(d, { ...d, files: [...d.files].reverse() })).toBe(true)
    expect(sameDraft(d, { ...d, files: d.files.slice(1) })).toBe(false)
  })

  it("begins with a template that has nothing to fix, under a free name", () => {
    expect(problems(template([]), [])).toEqual({})
    expect(template(["text-stats", "text-stats-2"]).name).toBe("text-stats-3")
  })

  it("says at its field what the server would refuse", () => {
    const d = { ...template([]), name: "Bad Name", description: "d".repeat(201), limits: { timeout_s: "0", memory_mib: "1.5", cpus: "x" } }
    expect(Object.keys(problems(d, []))).toEqual(["name", "description", "timeout_s", "memory_mib", "cpus"])
    expect(problems({ ...template([]), name: "new" }, [])).toHaveProperty("name")
    expect(problems({ ...template([]), name: "alpha" }, ["alpha"])).toHaveProperty("name")
    expect(problems({ ...d, name: "ok", description: "d", run: "none" }, [])).toEqual({})
  })

  it("refuses paths that leave the folder or clash", () => {
    for (const path of ["", "/a.py", "../a.py", "a/../b.py", "a//b.py", "a\\b.py", "SKILL.md", "x.txt", "noext", "x.txt/y.py", "a".repeat(198) + ".py"]) expect(pathError(path, ["x.txt"])).not.toBe("")
    for (const path of ["scripts/report.py", "Makefile", "ref/SKILL.md"]) expect(pathError(path, ["x.txt"])).toBe("")
  })

  it("is attached to an alias without touching its other skills", () => {
    const skills = ["a", { id: "b", force: true }]
    expect(withSkill(skills, "c", true)).toEqual([...skills, "c"])
    expect(withSkill(skills, "b", true)).toEqual(skills)
    expect(withSkill(skills, "b", false)).toEqual(["a"])
    expect(hasSkill(skills, "b")).toBe(true)
  })
})
