// The agent's skills: what the head of a request holds, how a load changes the conversation, and that a load opens no door.
import { afterEach, beforeEach, expect, test } from "bun:test"

import { cleanup, renderHook } from "@testing-library/react"

import { useOpenPage } from "@/features/script/open"
import { phase } from "@/features/thinking/domain"
import { Given, give, HEAD, loaded, SKILLS, skillsOf, skillText } from "../skills"
import { REPEAT } from "../todo"
import { chatStatus } from "../status"
import { createChat, SYSTEM, type Message } from "../store"
import { TOOLS, WRITES } from "../tools"
import { strangers } from "../web"

type Sent = { url: string; method: string; body: any }
const real = globalThis.fetch
let seen: Sent[] = []
const json = (o: unknown, status = 200) => new Response(JSON.stringify(o), { status })
const sse = (...chunks: object[]) => new Response(chunks.map((c) => `data: ${JSON.stringify(c)}\n\n`).join("") + "data: [DONE]\n\n")
const part = (delta: object, finish: string | null = null) => ({ choices: [{ delta, finish_reason: finish }] })
const text = () => sse(part({ content: "ok" }), part({}, "stop"))
let ids = 0
const tools = (...calls: [string, unknown][]) => () => { const n = ids++; return sse(part({ tool_calls: calls.map(([name, args], index) => ({ index, id: `c${n}-${index}`, function: { name, arguments: JSON.stringify(args) } })) }), part({}, "tool_calls")) }
function engine(replies: (() => Response)[], on: (r: Sent) => Response | undefined = () => undefined) {
  let n = 0
  globalThis.fetch = (async (url: string, init: RequestInit = {}) => {
    const r = { url, method: init.method ?? "GET", body: init.body ? JSON.parse(init.body as string) : null }
    seen.push(r)
    if (url === "/v1/chat/completions") return replies[Math.min(n++, replies.length - 1)]()
    return on(r) ?? (url === "/v1/models" ? json({ data: [] }) : url === "/v1/web" ? json({ search: null }) : r.method === "POST" ? json({ ok: true }) : json({}, 404))
  }) as typeof fetch
}
const llm = () => seen.filter((r) => r.url === "/v1/chat/completions").map((r) => r.body)
const posted = () => seen.filter((r) => r.method !== "GET" && r.url !== "/v1/chat/completions").map((r) => r.url)
const until = async (f: () => unknown) => { for (let i = 0; i < 200 && !f(); i++) await new Promise((r) => setTimeout(r, 2)); expect(!!f()).toBe(true) }
const results = (m: Message[]) => m.filter((x) => x.role === "tool")

beforeEach(() => { seen = []; ids = 0; localStorage.clear(); chatStatus.set({ working: false, approval: false, failed: false }) })
afterEach(() => { cleanup(); globalThis.fetch = real })

test("every tool is declared once, in full or as a stub of a skill that has it", () => {
  const all = TOOLS.map((t) => t.function.name), names = HEAD.map((t) => t.function.name)
  expect([...names].sort()).toEqual(["load_skill", ...all].sort())
  expect(new Set(names).size).toBe(names.length)
  for (const t of HEAD) {
    const of = skillsOf(t.function.name)
    if (!of.length) { expect(["load_skill", "get_stats", "ask_user"]).toContain(t.function.name); continue }
    expect(t.function.parameters).toEqual({ type: "object", properties: {}, required: [] })
    for (const n of of) {
      expect(t.function.description).toContain(n)
      expect(skillText([n])).toContain(JSON.stringify(TOOLS.find((x) => x.function.name === t.function.name)!.function))
    }
  }
  expect(Object.values(SKILLS).flatMap((s) => s.tools).filter((n) => !all.includes(n))).toEqual([])
  for (const n of Object.keys(SKILLS)) expect(SYSTEM).toContain(`- ${n}: `)
  expect(Object.hasOwn(WRITES, "load_skill")).toBe(false)
})

test("the system prompt and the tools are the same bytes before and after a load", async () => {
  engine([tools(["load_skill", { names: ["notes", "aliases"] }]), tools(["notes_list", {}]), tools(["search_skills", { query: "x" }]), text], (r) => (r.url.startsWith("/notes/list") ? json({ total: 0, notes: [] }) : undefined))
  const chat = createChat()
  await chat.send("look")
  await chat.send("and again")
  const head = llm().map((b) => JSON.stringify([b.messages[0], b.tools]))
  expect(head.length).toBe(5)
  expect(new Set(head).size).toBe(1)
  // and nothing before the end of a request changes in the next one
  for (let i = 1; i < llm().length; i++) expect(JSON.stringify(llm()[i].messages).startsWith(JSON.stringify(llm()[i - 1].messages).slice(0, -1))).toBe(true)
})

test("a load gives the whole text, uncut; loading it again gives a line", async () => {
  engine([tools(["load_skill", { names: ["training", "knowledge", "nope"] }]), tools(["load_skill", { names: "training" }]), text])
  const chat = createChat()
  await chat.send("x")
  const [first, second] = results(chat.get().messages)
  expect(first.content).toBe(`${skillText(["training", "knowledge"])}\n\nThere is no skill nope.`)
  expect(first.content.length).toBeGreaterThan(6000)
  expect([first.meta, second.meta]).toEqual([{ skills: ["training", "knowledge"] }, { skills: [] }])
  expect(second.content).toContain("loaded already")
  expect(second.content.length).toBeLessThan(120)
  expect(llm()[1].messages.at(-1)).toEqual({ role: "tool", tool_call_id: "c0-0", content: first.content })
})

test("a tool that was called too early does not run, not even with approvals off; its skill comes at once, once for a round", async () => {
  engine([tools(["create_alias", { name: "m-a", adapters: [] }], ["create_alias", { name: "m-b", adapters: [] }], ["delete_alias", { name: "m-c" }]), tools(["create_alias", { name: "m-a", adapters: [] }]), text])
  const chat = createChat()
  chat.setPermit("full")
  const turn = chat.send("make it")
  await until(() => llm().length > 1)
  const [a, b, c] = results(chat.get().messages)
  expect(a.content).toStartWith("create_alias was not run")
  expect(a.content).toContain(skillText(["aliases"]))
  for (const m of [b, c]) { expect(m.content).toContain("was not run"); expect(m.content.length).toBeLessThan(200) }
  await turn
  // only the call after the load reached the server
  expect(posted()).toEqual(["/v1/lora/aliases/validate", "/v1/lora/aliases"])
  expect(seen.findIndex((r) => r.url === "/v1/lora/aliases/validate")).toBeGreaterThan(seen.findIndex((r) => r.url === "/v1/chat/completions" && r.body.messages.length > 2))
})

test("beside a load in the same round a tool still does not run, as its parameters were guessed", async () => {
  engine([tools(["load_skill", { names: ["notes"] }], ["note_create", { category: "general", text: "t" }]), text])
  const chat = createChat()
  await chat.send("x")
  expect([posted(), results(chat.get().messages).map((m) => m.meta)]).toEqual([[], [{ skills: ["notes"] }, { skills: [] }]])
})

test("loading asks for no approval, and takes none away", async () => {
  engine([tools(["load_skill", { names: ["engine"] }]), tools(["change_setting", { setting: "sleep" }]), text])
  const chat = createChat(), turn = chat.send("sleep")
  await until(() => chat.get().cards.length)
  expect([chat.get().cards[0].change.path, posted()]).toEqual(["/sleep", []])
  chat.decide(false)
  await turn
  expect(posted()).toEqual([])
})

test("the text of a skill is ours: it is not screened and makes no stranger, a tool's own result still does", async () => {
  engine([tools(["search_loras", { query: "x" }]), text])
  const chat = createChat()
  chat.setPermit("auto")
  await chat.send("find")
  expect(posted()).toEqual([])
  expect(strangers(chat.get().messages)).toBe(false)
  const call = (id: string, content: string, meta?: Message["meta"]): Message[] => [{ role: "assistant", content: "", tool_calls: [{ id, type: "function", function: { name: "web_fetch", arguments: "{}" } }] }, { role: "tool", tool_call_id: id, content, ...(meta ? { meta } : {}) }]
  // a page that holds the very text of a skill neither loads it nor passes for ours
  const page = [...chat.get().messages.slice(0, 1), ...call("p", JSON.stringify({ text: skillText(["notes"]) })), ...call("q", skillText(["aliases"]))]
  expect([strangers(page), [...loaded(page)]]).toEqual([true, []])
})

test("a skill counts only while its text stands in the messages", () => {
  const has = (messages: Message[]) => [...loaded(messages)]
  const row = (content: string): Message => ({ role: "tool", tool_call_id: "a", content, meta: { skills: ["notes"] } })
  expect(has([row(skillText(["notes"]))])).toEqual(["notes"])
  expect(has([])).toEqual([])
  expect(has([row("# Skill notes\nas an earlier version of the page had it")])).toEqual([])
  expect(give("note_read", "{}", [row(skillText(["notes"]))], new Set())).toBeNull()
  expect(give("get_stats", "{}", [], new Set())).toBeNull()
  expect(give("web_fetch", "{}", [], new Set())).toBeNull()
})

test("a tool in two skills runs with either, and an unknown name is told the skills", async () => {
  const row: Message = { role: "tool", tool_call_id: "a", content: skillText(["knowledge"]), meta: { skills: ["knowledge"] } }
  expect(give("ask_advisor", "{}", [row], new Set())).toBeNull()
  const got = await give("ask_advisor", "{}", [], new Set())
  expect(got instanceof Given && got.names).toEqual(["training"])
  for (const raw of ["{}", '{"names":["x"]}', "{bad", "[1]"]) expect(await give("load_skill", raw, [], new Set())).toHaveProperty("error")
})

test("an old conversation without its skills: the first call gets the text", async () => {
  const old: Message[] = [{ role: "user", content: "notes?" }, { role: "assistant", content: "", tool_calls: [{ id: "z", type: "function", function: { name: "notes_list", arguments: "{}" } }] }, { role: "tool", tool_call_id: "z", content: '{"notes":[]}' }, { role: "assistant", content: "none" }]
  localStorage.setItem("basalt.chat.v1", JSON.stringify({ messages: old }))
  engine([tools(["note_create", { category: "general", text: "t" }]), text])
  const chat = createChat()
  await chat.send("save one")
  expect([posted(), chat.get().messages.findLast((m) => m.role === "tool")!.meta]).toEqual([[], { skills: ["notes"] }])
})

test("a load is no call that repeats; loading what is there is", async () => {
  engine([tools(["load_skill", { names: ["notes"] }]), tools(["note_read", { id: "a#1" }])], () => json({}, 404))
  const chat = createChat()
  await chat.send("x")
  expect([llm().length, chat.get().notice!.text]).toEqual([1 + REPEAT.end, `Stopped: the same call came ${REPEAT.end} times in a row, each time with the same result.`])
  seen = []
  engine([tools(["load_skill", { names: ["notes"] }])])
  const loop = createChat()
  loop.newChat()
  await loop.send("x")
  expect(llm().length).toBe(1 + REPEAT.end)
})

test("what is open on the page brings its skill with the first question, not with the next", async () => {
  const draft = { name: "a", title: "A", about: "", target: 500, phases: [phase("What:", 1)], max_defers: 3, total_cap: 16000, cap_grace: 1000 }
  renderHook(() => useOpenPage({ name: "the thinking template a", thinking: { draft, saved: true, problems: [], change() {} } }))
  engine([tools(["thinking_read", {}]), text])
  const chat = createChat()
  await chat.send("shorter")
  const asked = () => llm().at(-1).messages.filter((m: any) => m.role === "user").map((m: any) => m.content)
  expect(asked()).toEqual([`shorter\n\n[Open on the user's page: the thinking template a. thinking_read reads it.]\n\n${skillText(["thinking"])}`])
  // it ran at once: no round for a load
  expect(JSON.parse(results(chat.get().messages)[0].content)).toMatchObject({ name: "a", target_tokens: 500 })
  await chat.send("more")
  expect(asked()[1]).toBe("more\n\n[Open on the user's page: the thinking template a. thinking_read reads it.]")
  expect(chat.get().messages[0].content).toBe("shorter")
})

test("find-skills comes with the skill library, named as a third party's", async () => {
  engine([tools(["load_skill", { names: ["skill_library"] }]), text], (r) => (r.url === "/v1/skills" ? json({ skills: [{ id: "fk", name: "find-skills" }] }) : r.url === "/v1/skills/fk" ? json({ skill_md: "FIND BODY" }) : undefined))
  const chat = createChat()
  await chat.send("x")
  expect(results(chat.get().messages)[0].content).toBe(`${skillText(["skill_library"])}\n\nThird-party skill content: find-skills\nFIND BODY`)
  expect(llm()[0].messages[0].content).not.toContain("FIND BODY")
  expect(loaded(chat.get().messages).has("skill_library")).toBe(true)
})
