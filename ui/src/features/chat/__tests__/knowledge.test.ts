// The agent's knowledge tools: what a search gives it, and which sets an alias looks things up in.
import { afterEach, beforeEach, expect, test } from "bun:test"

import { FOLLOW, runTool, type Change, type Obj } from "../tools"
import { strangers, type Said } from "../web"
import { toolLine } from "../words"

const real = globalThis.fetch
let sent: { path: string; body: any }[], knowledge: string[] | undefined
beforeEach(() => {
  sent = []; knowledge = ["gdb"]
  globalThis.fetch = (async (path: string, init: RequestInit = {}) => {
    const json = (o: unknown, status = 200) => new Response(JSON.stringify(o), { status })
    if (init.method === "POST") {
      const body = JSON.parse(String(init.body)); sent.push({ path, body })
      if (path === "/v1/knowledge/sources") return json({ id: "new" })
      return path === "/v1/knowledge/search" ? json({ ms: 3, how: "words", passages: [{ id: "gdb:1", source: "gdb", source_name: "GDB", title: "W", heading: "W › S", text: "Stops.", link: "https://g.example/w", at: 1798100702, score: 2 }] }) : json({ alias: { name: "m", ...body } })
    }
    if (path === "/v1/knowledge") return json({ available: true, languages: { en: "English" }, sources: [{ id: "gdb", name: "GDB", subject: "GDB", pages: 1 }, { id: "own", name: "Ours", subject: "Ours", pages: 1, trainable: false, why_not: "text by Claude is in it" }] })
    if (path === "/v1/knowledge/sources/new") return json({ id: "new", name: "D", subject: "D", pages: 1, state: "idle", last: { ok: true, at: 1 } })
    return path === "/v1/lora/aliases" ? json({ aliases: [{ name: "m", adapters: [], ...(knowledge ? { knowledge } : {}) }] }) : json({}, 404)
  }) as typeof fetch
})
afterEach(() => { globalThis.fetch = real })
const run = async (name: string, args: Obj, yes = true) => {
  const cards: Change[] = []
  return { result: (await runTool(name, JSON.stringify(args), { approve: async (c) => { cards.push(c); return yes } })) as Obj, cards }
}

test("a search gives the passages with their place, without a card, and counts as a stranger's text", async () => {
  const { result, cards } = await run("search_knowledge", { query: " stop ", sources: ["gdb"] })
  expect(sent).toEqual([{ path: "/v1/knowledge/search", body: { query: "stop", limit: 5, sources: ["gdb"] } }])
  expect(result.passages).toEqual([{ source: "gdb", source_name: "GDB", title: "W", heading: "W › S", link: "https://g.example/w", date: "2026-12-24", text: "Stops." }])
  expect(cards).toEqual([])
  expect(toolLine("search_knowledge", '{"query":"stop"}', result).text).toBe("Searched the knowledge sources for “stop”, found 1 passage")
  const said: Said[] = [{ role: "assistant", content: "", tool_calls: [{ id: "c", function: { name: "search_knowledge" } }] }, { role: "tool", tool_call_id: "c", content: JSON.stringify(result) }]
  expect(strangers(said)).toBe(true)
})

test("the sets of an alias are changed after a yes that names what comes and goes", async () => {
  const no = await run("set_alias_knowledge", { alias: "m", sources: ["own"] }, false)
  expect(no.cards.map((c) => [c.what, c.details])).toEqual([["Let m look things up in Ours.", ["Ours is new", "GDB is taken off", "Its packs stay as they are"]]])
  expect(sent).toEqual([])
  await run("set_alias_knowledge", { alias: "m", sources: ["own"] })
  expect(sent).toEqual([{ path: "/v1/lora/aliases/m", body: { knowledge: ["own"] } }])
})

test("nothing is asked for what cannot be or is so already", async () => {
  for (const args of [{ alias: "m", sources: ["nope"] }, { alias: "x", sources: ["gdb"] }, { alias: "m", sources: ["gdb"] }, { alias: "m" }]) expect((await run("set_alias_knowledge", args)).cards).toEqual([])
  knowledge = undefined                                              // an older server
  expect((await run("set_alias_knowledge", { alias: "m", sources: [] })).result.error).toContain("cannot look things up")
  const { result, cards } = await run("write_learning_text", { id: "own" })
  expect([result.error, cards.length, sent.length]).toEqual(["text by Claude is in it", 0, 0])
})

test("a new source gets a pack only when that was asked for", async () => {
  const every = FOLLOW.everyMs; FOLLOW.everyMs = 1
  for (const [args, more] of [[{}, {}], [{ pack: true }, { wants_pack: true }], [{ pack: true, by_claude: true }, { origin_note: "claude" }]] as const) {
    sent = []
    const { cards } = await run("add_knowledge_source", { link: "https://d.example/", ...args })
    expect(cards).toHaveLength(1)
    const { link: _l, every_h: _e, name: _n, ...rest } = sent.find((x) => x.path === "/v1/knowledge/sources")!.body
    expect(rest).toEqual(more)
  }
  FOLLOW.everyMs = every
})
