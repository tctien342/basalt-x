// Every tool that writes something lasting asks the user once a stranger's text stands in the conversation, and sends nothing on a no.
import { afterEach, beforeEach, expect, test } from "bun:test"

import { cleanup, renderHook } from "@testing-library/react"

import { useOpenPage } from "@/features/script/open"
import { draftOf } from "@/features/tools/domain"
import { own } from "../../../../dev/tools-server"
import { runTool, TOOLS, webTools, WRITES, type Change, type Obj } from "../tools"
import { template } from "@/features/models/skillDraft"
import type { Said } from "../web"

/** These change nothing that stays. A new tool goes here only when that is true of it; else into WRITES. */
const READERS = `get_stats notes_list note_search note_read note_history get_engine_settings list_adapters list_aliases validate_alias test_alias suggest_test_prompts list_skills search_skills
  list_training_jobs read_training_job get_training_options search_datasets inspect_dataset search_loras inspect_lora list_knowledge search_knowledge find_library ask_user ask_advisor list_knowledge_packs script_read script_try tool_read tool_write skill_read list_comparisons read_comparison skill_write thinking_list thinking_read thinking_write thinking_try web_search web_fetch`.split(/\s+/)
const SHA = "b".repeat(40)
/** A call of each tool with a card of its own that gets as far as the card. */
const OWN: Record<string, Obj> = {
  change_setting: { setting: "sleep" }, set_engine_settings: { set: { spec: 2 } }, delete_alias: { name: "m" }, add_lora: { repo: "o/x", revision: SHA, id: "x" }, remove_lora: { id: "x" },
  control_training: { id: "t", action: "start" }, set_training_beside_chats: { prepare: "off" }, set_comparisons_beside_requests: { when_busy: "pause" }, create_training_set: { name: "T", sources: [{ repo: "o/x" }] },
  add_knowledge_source: { link: "https://docs.example/" }, write_learning_text: { id: "k" }, set_job_model: { job: "j", by: "m" }, set_alias_packs: { alias: "m", packs: [{ id: "p", on: true }] }, set_alias_knowledge: { alias: "m", sources: ["k"] },
  tool_try: { args: { symbol: "A" } }, tool_save: {}, skill_try: { command: "ls" }, skill_save: {}, thinking_save: { name: "t", target_tokens: 700 }, thinking_delete: { name: "t" },
  add_comparisons: { tests: [{ title: "T", from: "own", text: "a riddle" }], aliases: [{ name: "m" }, { name: "n" }] }, control_comparison: { action: "pause" },
}
const ANSWERS: Record<string, unknown> = {
  "/v1/models": { data: [{ id: "m" }, { id: "n" }] },
  "/v1/engine/settings": { settings: [{ key: "spec", group: "draft", label: "Drafts", help: "h", type: "int", value: 3, default: 3, min: 0, max: 8, hot: true, changed: false }] },
  "/v1/lora": { adapters: [{ id: "x", kind: "lora", status: "testing", aliases: [] }] }, "/v1/train/jobs/t": { id: "t", name: "T", state: "ready" }, "/v1/train/defaults": { server_settings: [{ key: "prepare", label: "Texts" }] },
  "/v1/train/sets/plan": { job: null, name: "T", about: "a", eval_share: 0.1, sources: [{ repo: "o/x", revision: SHA, config: "c", split: "s", mapping: {}, filters: {}, origin: { kind: "human", models: [] }, files: [1, 1], bytes: 1 }] },
  "/v1/knowledge": { available: true, sources: [{ id: "k", name: "K", subject: "K", pages: 1 }], languages: { en: "English" }, trained: ["en"], who: {} },
  "/v1/lora/aliases": { aliases: [{ name: "m", adapters: [], knowledge: [] }] }, "/v1/comparisons/setting": { when_busy: "share", limit: null, can_limit: true, why_not: null },
  "/v1/helper": { helper: null, aliases: ["m"], jobs: [{ key: "j", label: "J", does: "d", default: "m" }] }, "/v1/thinking/templates": { templates: [{ name: "t", title: "T", about: "", target_tokens: 500, phases: [{ text: "What:", share: 1 }], updated: 1, used_by: [] }] }, "/v1/ple/packs": { packs: { p: { name: "P" } }, aliases: {} },
}
/** Posts that only ask the server something. */
const ASKING = ["/v1/train/sets/plan"]
const real = globalThis.fetch
let sent: string[] = []
beforeEach(() => {
  sent = []; localStorage.clear()
  globalThis.fetch = (async (url: string, init: RequestInit = {}) => {
    if ((init.method ?? "GET") !== "GET" && !ASKING.includes(url)) sent.push(url)
    const body = ANSWERS[url] ?? (url.startsWith("https://huggingface.co/") ? { id: "o/x", sha: SHA, siblings: [{ rfilename: "adapter_model.safetensors", size: 1 }] } : undefined)
    return new Response(JSON.stringify(body ?? {}), { status: body ? 200 : 404 })
  }) as typeof fetch
})
afterEach(() => { cleanup(); globalThis.fetch = real })

const after = (tool: string): Said[] => [{ role: "user", content: "hi" }, { role: "assistant", content: "", tool_calls: [{ id: "c1", function: { name: tool } }] }, { role: "tool", tool_call_id: "c1", content: "{}" }]
const run = async (name: string, args: Obj, said: Said[], yes = false) => {
  const cards: Change[] = []
  const result = await runTool(name, JSON.stringify(args), { said, approve: async (c) => { cards.push(c); return yes } }) as Obj
  return { result, cards }
}

test("every tool is known as one that writes or one that reads", () => {
  const all = [...TOOLS, ...webTools(["a"])].map((t) => t.function.name)
  expect(all.filter((n) => Object.hasOwn(WRITES, n) === READERS.includes(n))).toEqual([])
  expect(Object.keys(WRITES).filter((n) => !all.includes(n))).toEqual([])
  expect(Object.keys(OWN).sort()).toEqual(Object.keys(WRITES).filter((n) => !WRITES[n]).sort())
})

test("after a page every one of them asks, and a no sends nothing", async () => {
  // a System tool with a change that is not saved, for tool_try and tool_save
  renderHook(() => useOpenPage({ name: "the editor", tool: { draft: { ...draftOf(own()), label: "Other" }, saved: own(), system: { ready: true, why: null, user: "u" }, waits: false, tried: null, change() {}, showTry() {}, showSaved() {} },
    skill: { draft: { ...template([]), run: "net" }, saved: null, taken: [], user: "u", waits: false, tried: null, change() {}, showTry() {}, showSaved() {} } }))
  const wrong: unknown[] = []
  for (const name of Object.keys(WRITES)) {
    sent = []
    const { result, cards } = await run(name, OWN[name] ?? { id: "x", name: "m", text: "t" }, after("web_fetch"))
    if (cards.length !== 1 || sent.length || !(result.declined || result.rejected)) wrong.push([name, cards.length, sent, result])
  }
  expect(wrong).toEqual([])
})

test("the card holds all that would be written; without a stranger's text it is written at once", async () => {
  const args = { name: "m-a", adapters: [], instructions: "One.\nTwo.", about: "b" }
  const { cards } = await run("update_alias", args, after("script_read"))
  expect([cards[0].details, cards[0].code]).toEqual([["name: m-a", "adapters: []", "about: b"], [{ label: "instructions", text: "One.\nTwo." }]])
  for (const said of [[], after("note_read")]) {
    sent = []
    expect([(await run("update_alias", args, said)).cards.length, sent]).toEqual([0, ["/v1/lora/aliases/m-a"]])
  }
  sent = []
  await run("update_alias", args, after("web_search"), true)
  expect(sent).toEqual(["/v1/lora/aliases/m-a"])
})
