// The assistant's tools for the Skill studio, against a page that is open and a made-up server.
import { afterEach, beforeEach, expect, test } from "bun:test"
import { cleanup, renderHook } from "@testing-library/react"

import { draftOf, template, type OwnSkill, type SkillDraft } from "@/features/models/skillDraft"
import { useOpenPage, type OpenSkill } from "@/features/script/open"
import { SKILLS } from "../skills"
import { openNote, runTool, type Change, type Obj } from "../tools"

const real = globalThis.fetch
const OWN: OwnSkill = { id: "report", name: "report", description: "Use it.", source: { own: true }, rev: 3, run: "net", body: "# Report\n", texts: { "scripts/a.py": "print(1)\n" }, users: ["m-coder"] }
let sent: { path: string; body: any }[], draft: SkillDraft, saved: OwnSkill | null, status: number
beforeEach(() => {
  sent = []; status = 200; localStorage.clear()
  globalThis.fetch = (async (path: string, init: RequestInit = {}) => {
    if (path === "/v1/tools/env") return new Response(JSON.stringify({ entries: [{ name: "IMAGE_KEY", hidden: true, about: "pictures", used_by: [] }] }))
    const body = JSON.parse(String(init.body)); sent.push({ path, body })
    return new Response(JSON.stringify(path.endsWith("/try") ? { ok: true, exit: 0, output: "1\n", errors: "", error: null, ms: 9, cut: 0 } : { skill: { ...OWN, ...body, texts: body.files, rev: 4 } }), { status })
  }) as typeof fetch
})
afterEach(() => { cleanup(); globalThis.fetch = real })
function page(skill: OwnSkill | null, more: Partial<OpenSkill> = {}) {
  saved = skill; draft = skill ? draftOf(skill) : template([])
  renderHook(() => useOpenPage({ name: "the studio", skill: { get draft() { return draft }, get saved() { return saved }, taken: ["other"], user: "basalt-tools", waits: false, tried: null, change: (to) => { draft = to }, showTry() {}, showSaved: (_, now) => { saved = now }, ...more } }))
}
const run = async (name: string, args: Obj = {}, yes = true, tries = new Map<string, number>()) => {
  const cards: Change[] = []
  return { result: await runTool(name, JSON.stringify(args), { tries, approve: async (c) => { cards.push(c); return yes } }) as any, cards }
}

test("the open skill is read with its files, one too long for that by its path", async () => {
  expect((await run("skill_read")).result.error).toContain("no skill is open")
  page(OWN)
  expect(openNote()).toContain("skill_studio")
  expect((await run("skill_read")).result).toMatchObject({ name: "report", run: "net", saved: true, problems: [], files: [{ path: "SKILL.md", text: "# Report\n" }, { path: "scripts/a.py", text: "print(1)\n" }] })
  draft = { ...draft, files: [{ path: "long.md", text: "x".repeat(30_000) }] }
  expect((await run("skill_read")).result.files[1]).toMatchObject({ path: "long.md", characters: 30_000 })
  expect((await run("skill_read", { path: "long.md" })).result.text).toHaveLength(30_000)
})

test("files and fields are changed one by one in the studio only, and what is wrong is said", async () => {
  page(null)
  await run("skill_write", { name: "sales", description: "Use when sales are asked for.", run: "net", timeout_s: 60 })
  await run("skill_write", { path: "scripts/stats.py", delete: true })
  await run("skill_write", { path: "scripts/sales.py", text: "print(2)\n" })
  await run("skill_write", { path: "SKILL.md", text: "---\nname: sales\n---\n\n# Sales\n" })
  const last = await run("skill_write", { path: "scripts/sales.py", old: "2", new: "3" })
  expect([last.result.ok, last.result.problems, last.cards, sent]).toEqual([true, [], [], []])
  expect(draft).toMatchObject({ name: "sales", run: "net", body: "# Sales\n", files: [{ path: "scripts/sales.py", text: "print(3)\n" }], limits: { timeout_s: "60" } })
  for (const [args, why] of [[{ path: "../x.py", text: "" }, "path"], [{ path: "scripts/sales.py", old: "9", new: "" }, "0 times"], [{ path: "SKILL.md", delete: true }, "stays"], [{ path: "no.py", delete: true }, "no.py"], [{ run: "root" }, "none, sandbox, net, system"], [{ text: "x" }, "which file"], [{ name: "sales" }, "nothing is different"]] as const)
    expect((await run("skill_write", args)).result.error).toContain(why)
  expect((await run("skill_write", { name: "other" })).result.problems).toHaveLength(1)
})

test("a try asks unless it runs in the plain sandbox, and there are five", async () => {
  page(OWN)
  const no = await run("skill_try", { command: "python scripts/a.py" }, false)
  expect([no.result.declined, sent.length, no.cards[0].what.includes("local network")]).toEqual([true, 0, true])
  draft = { ...draft, run: "sandbox" }
  const tries = new Map<string, number>()
  for (let i = 0; i < 5; i++) expect((await run("skill_try", { command: "python scripts/a.py" }, false, tries))).toMatchObject({ result: { ok: true, output: "1\n", tries_left: 4 - i }, cards: [] })
  expect((await run("skill_try", { command: "x" }, true, tries)).result.error).toContain("5 times")
  expect(sent[0]).toMatchObject({ path: "/v1/skills/try", body: { command: "python scripts/a.py", files: { "scripts/a.py": "print(1)\n" }, run: "sandbox" } })
  draft = { ...draft, run: "none" }
  expect((await run("skill_try", { command: "x" })).result.error).toContain("run is none")
})

test("a save always asks, shows every file and sends the version it was made from", async () => {
  page(OWN)
  expect((await run("skill_save")).result.error).toContain("nothing to save")
  await run("skill_write", { description: "Better." })
  const no = await run("skill_save", {}, false)
  expect([no.result.declined, sent.length, no.cards[0].code!.map((c) => c.label)]).toEqual([true, 0, ["SKILL.md", "scripts/a.py"]])
  expect((await run("skill_save")).result).toMatchObject({ ok: true, name: "report", version: 4 })
  expect(sent[0]).toMatchObject({ path: "/v1/skills/report/save", body: { rev: 3, description: "Better." } })
  await run("skill_write", { description: "Again." })
  status = 409
  expect((await run("skill_save")).result.error).toContain("somewhere else")
})

test("the guide names every way of running and only tools it has", () => {
  const { how, tools } = SKILLS.skill_studio
  for (const word of [...tools, "none;", "sandbox (", "net (", "system ("]) expect(how).toContain(word)
})

test("a variable is picked by name, its value is not read, and the yes for a run names it", async () => {
  page(OWN)
  expect((await run("skill_read")).result).toMatchObject({ env: [], env_the_user_has: ["IMAGE_KEY: pictures"] })
  expect((await run("skill_write", { env: "IMAGE_KEY" })).result.error).toContain("env")
  expect((await run("skill_write", { env: ["IMAGE_KEY"] })).result.ok).toBe(true)
  expect(draft.env).toEqual(["IMAGE_KEY"])
  const { cards } = await run("skill_try", { command: "python3 scripts/a.py" })
  expect(cards[0].details).toContain("Variables: IMAGE_KEY")
  expect(sent.at(-1)!.body.env).toEqual(["IMAGE_KEY"])
})
