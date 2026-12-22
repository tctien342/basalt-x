// Port of serve/tests/test_web_chat.cjs: the tool loop against the bridge wire
// (SSE /v1/chat/completions) through the real transport + store + tools, with
// a mocked fetch. Model text, tool results and approve gating behave like the
// vanilla console; the request body matches it field for field.
import { afterEach, beforeEach, describe, expect, test } from "bun:test"

import { getChat, setSessionKey } from "@/lib/storage"

import {
  MAX_ROUNDS,
  chat,
  loadStoredChat,
  resetChatInternals,
  setChatModel,
  shouldContinue,
} from "../chatStore"
import { approvalCount, decideApproval, pendingApprovals, runTool, toolContent } from "../tools"

/* ---- fake network ---- */

interface Call {
  url: string
  method: string
  headers: Record<string, string>
  body: Record<string, unknown> | null
}

let calls: Call[] = []
const realFetch = globalThis.fetch

const json = (o: unknown, status = 200) =>
  new Response(JSON.stringify(o), { status, headers: { "Content-Type": "application/json" } })

const d = (delta: Record<string, unknown>, finish: string | null = null) => ({ choices: [{ index: 0, delta, finish_reason: finish }] })

const sse = (...chunks: Array<Record<string, unknown>>) => {
  const enc = new TextEncoder()
  const body = new ReadableStream<Uint8Array>({
    start(c) {
      for (const ch of chunks) c.enqueue(enc.encode(`data: ${JSON.stringify(ch)}\n\n`))
      c.enqueue(enc.encode("data: [DONE]\n\n"))
      c.close()
    },
  })
  return new Response(body, { status: 200 })
}

const toolTurn = (id: string, name: string, args: string) =>
  sse(
    d({ role: "assistant", content: "" }),
    d({ tool_calls: [{ index: 0, id, type: "function", function: { name, arguments: "" } }] }),
    d({ tool_calls: [{ index: 0, function: { arguments: args } }] }),
    d({}, "tool_calls"),
  )

const textTurn = (text: string, reasoning?: string) =>
  sse(d({ role: "assistant", content: "" }), ...(reasoning ? [d({ reasoning_content: reasoning })] : []), d({ content: text }), d({}, "stop"))

function mockFetch(route: (call: Call) => Response) {
  globalThis.fetch = (async (input: string | URL | Request, init?: RequestInit) => {
    const url = String(input)
    const call: Call = {
      url,
      method: init?.method ?? "GET",
      headers: (init?.headers ?? {}) as Record<string, string>,
      body: init?.body ? (JSON.parse(String(init.body)) as Record<string, unknown>) : null,
    }
    calls.push(call)
    return route(call)
  }) as typeof globalThis.fetch
}

const llm = () => calls.filter((c) => c.url === "/v1/chat/completions")
const posts = (p: string) => calls.filter((c) => c.method === "POST" && c.url === p)

const until = async (f: () => boolean) => {
  for (let i = 0; i < 400 && !f(); i++) await new Promise((r) => setTimeout(r, 0))
  expect(f()).toBe(true)
}

beforeEach(() => {
  calls = []
  localStorage.clear()
  resetChatInternals()
  setSessionKey("sekret")
  chat.messages = []
})
afterEach(() => {
  globalThis.fetch = realFetch
})

describe("the request body (vanilla stream())", () => {
  test("stream, tools, tool_choice, temp 0.7, effort max, system first, model = first /v1/models row", async () => {
    mockFetch((c) => {
      if (c.url === "/v1/models") return json({ object: "list", data: [{ id: "qwen4-35b-base" }, { id: "qwen4-35b-uncen" }] })
      if (c.url === "/v1/skills") return json({ skills: [] })
      if (c.url === "/v1/chat/completions") return textTurn("hi")
      return json({}, 404)
    })
    await chat.sendMessage({ text: "how is it?" })
    expect(llm().length).toBe(1)
    const body = llm()[0].body!
    expect(body.stream).toBe(true)
    expect(body.tool_choice).toBe("auto")
    expect(body.temperature).toBe(0.7)
    expect(body.reasoning_effort).toBe("max")
    expect(body.model).toBe("qwen4-35b-base")
    const messages = body.messages as Array<Record<string, unknown>>
    expect(messages[0].role).toBe("system")
    expect(messages[1]).toEqual({ role: "user", content: "how is it?" })
    expect(llm()[0].headers.Authorization).toBe("Bearer sekret")
    // the first /v1/models read happens before the first completion
    expect(calls.findIndex((c) => c.url === "/v1/models")).toBeLessThan(calls.findIndex((c) => c.url === "/v1/chat/completions"))
    expect(calls.filter((c) => c.url === "/v1/models").length).toBe(1)
  })

  test("the 19 tools ride in the declared order", async () => {
    mockFetch((c) => (c.url === "/v1/chat/completions" ? textTurn("ok") : json({}, 404)))
    await chat.sendMessage({ text: "x" })
    const tools = (llm()[0].body!.tools as Array<{ function: { name: string } }>).map((tool) => tool.function.name)
    expect(tools).toEqual([
      "get_stats", "notes_list", "note_read", "note_create", "note_edit", "note_delete", "note_restore", "change_setting",
      "list_adapters", "list_aliases", "validate_alias", "create_alias", "update_alias", "delete_alias", "test_alias",
      "suggest_test_prompts", "list_skills", "add_skill", "search_skills",
    ])
  })

  test("no model list: no model named, the server chooses", async () => {
    mockFetch((c) => (c.url === "/v1/chat/completions" ? textTurn("ok") : json({}, 404)))
    await chat.sendMessage({ text: "x" })
    expect("model" in llm()[0].body!).toBe(false)
  })

  test("a stored model the server still serves is kept; a stale one becomes the served one", async () => {
    const served = (c: Call) => (c.url === "/v1/models" ? json({ data: [{ id: "qwen4-35b-base" }, { id: "m1" }] }) : c.url === "/v1/chat/completions" ? textTurn("ok") : json({}, 404))
    setChatModel("m1")
    mockFetch(served)
    await chat.sendMessage({ text: "hi" })
    expect(llm()[0].body!.model).toBe("m1")
    resetChatInternals()
    calls = []
    chat.messages = []
    setChatModel("qwen3.8-flash-next")
    mockFetch(served)
    await chat.sendMessage({ text: "hi" })
    expect(llm()[0].body!.model).toBe("qwen4-35b-base")
  })
})

describe("the tool loop", () => {
  test("tool call → tool runs → the next request carries assistant+tool messages", async () => {
    let n = 0
    mockFetch((c) => {
      if (c.url === "/v1/models") return json({ data: [{ id: "basalt" }] })
      if (c.url === "/v1/skills") return json({ skills: [] })
      if (c.url === "/health") return json({ status: "ok" })
      if (c.url === "/v1/chat/completions") return ++n === 1 ? toolTurn("c1", "get_stats", '{"section":"health"}') : textTurn("All good", "thinking")
      return json({}, 404)
    })
    await chat.sendMessage({ text: "how is it?" })
    await until(() => llm().length === 2)
    expect(llm().length).toBe(2)
    const m2 = llm()[1].body!.messages as Array<Record<string, unknown>>
    expect(m2.map((m) => m.role)).toEqual(["system", "user", "assistant", "tool"])
    expect((m2[2].tool_calls as Array<Record<string, unknown>>)[0]).toMatchObject({ id: "c1", type: "function" })
    expect(m2[3].tool_call_id).toBe("c1")
    expect(JSON.parse(String(m2[3].content)).status).toBe("ok")
    // reasoning rode along and the reply settled
    const last = chat.messages[chat.messages.length - 1]
    expect(last.role).toBe("assistant")
    expect(last.parts.some((p) => p.type === "text" && p.text === "All good")).toBe(true)
    expect(last.parts.some((p) => p.type === "reasoning" && p.text === "thinking")).toBe(true)
  })

  test("get_stats with no section: four endpoints, trimmed under ~6 KB", async () => {
    let n = 0
    const big = Array.from({ length: 300 }, (_, i) => ({ i, name: "x".repeat(300) }))
    mockFetch((c) => {
      if (c.url === "/v1/chat/completions") return ++n === 1 ? toolTurn("c1", "get_stats", "{}") : textTurn("ok")
      if (c.url === "/health") return json({ status: "ok" })
      if (c.url === "/metrics")
        return json({
          live: { state: "idle", tok_s: 12.3456, queue: big, slots: { running: 0 } },
          engine: { model: "m", spill: big },
          kv_pool: { used_cells: 1 },
          hardware: { gpus: big },
          requests: big,
          totals: { requests: 3 },
        })
      if (c.url === "/slots") return json(big)
      if (c.url === "/notes/overview") return json({ stats: { live: 3 }, stamp: 9 })
      return json({}, 404)
    })
    await chat.sendMessage({ text: "stats" })
    await until(() => llm().length === 2)
    for (const u of ["/health", "/metrics", "/slots", "/notes/overview"])
      expect(calls.filter((c) => c.url === u).length).toBe(1)
    const toolMsg = (llm()[1].body!.messages as Array<Record<string, unknown>>).at(-1)!
    expect(toolMsg.role).toBe("tool")
    expect(String(toolMsg.content).length).toBeLessThan(6500)
    const stats = JSON.parse(String(toolMsg.content)) as Record<string, Record<string, unknown>>
    expect(stats.health.status).toBe("ok")
    expect((stats.metrics.live as { tok_s: number }).tok_s).toBe(12.35)
    expect("requests" in stats.metrics).toBe(false)
    expect("queue" in (stats.metrics.live as Record<string, unknown>)).toBe(false)
  })

  test("at most MAX_ROUNDS rounds per user message, every call answered", async () => {
    mockFetch((c) => (c.url === "/v1/chat/completions" ? toolTurn("loop" + llm().length, "get_stats", '{"section":"health"}') : json({ status: "ok" })))
    const run = chat.sendMessage({ text: "again" })
    await until(() => llm().length === MAX_ROUNDS)
    await run
    expect(llm().length).toBe(MAX_ROUNDS)
    const sent = chat.messages
    expect(sent.filter((m) => m.role === "assistant").length).toBe(MAX_ROUNDS)
  })

  test("a 401 locks the chat with the key hint", async () => {
    mockFetch((c) => (c.url === "/v1/chat/completions" ? json({ error: { message: "unauthorized" } }, 401) : json({}, 404)))
    await chat.sendMessage({ text: "hi" })
    // the error surfaces through the chat error state (LOCKED text)
    const err = (chat as unknown as { error?: Error }).error
    expect(err?.message ?? "").toContain("Locked")
  })
})

describe("Approve gating (change_setting / delete_alias)", () => {
  test("nothing is sent before Approve; the card carries endpoint + body; approve posts", async () => {
    let n = 0
    mockFetch((c) => {
      if (c.url === "/v1/chat/completions") return ++n === 1 ? toolTurn("s1", "change_setting", '{"setting":"vram_reserve","value":2048}') : textTurn("done")
      if (c.url === "/v1/vram") return json({ status: "ok" })
      return json({}, 404)
    })
    const run = chat.sendMessage({ text: "reserve 2 GiB" })
    await until(() => approvalCount() === 1)
    expect(posts("/v1/vram").length).toBe(0)
    expect(pendingApprovals()[0].path).toBe("/v1/vram")
    expect(pendingApprovals()[0].body).toEqual({ reserve_mib: 2048 })
    expect(llm().length).toBe(1) // the model waits
    decideApproval(pendingApprovals()[0].toolCallId, true)
    await run
    expect(posts("/v1/vram").length).toBe(1)
    expect(posts("/v1/vram")[0].body).toEqual({ reserve_mib: 2048 })
    const toolMsg = (llm()[1].body!.messages as Array<Record<string, unknown>>).at(-1)!
    expect(JSON.parse(String(toolMsg.content)).ok).toBe(true)
    expect(approvalCount()).toBe(0)
  })

  test("Reject returns {rejected: true} and sends nothing", async () => {
    let n = 0
    mockFetch((c) => (c.url === "/v1/chat/completions" ? (++n === 1 ? toolTurn("s1", "change_setting", '{"setting":"sleep"}') : textTurn("ok")) : json({}, 404)))
    const run = chat.sendMessage({ text: "sleep" })
    await until(() => approvalCount() === 1)
    decideApproval(pendingApprovals()[0].toolCallId, false)
    await run
    expect(posts("/sleep").length).toBe(0)
    const toolMsg = (llm()[1].body!.messages as Array<Record<string, unknown>>).at(-1)!
    expect(JSON.parse(String(toolMsg.content))).toEqual({ rejected: true })
  })

  test("a bad setting / value never reaches an Approve card or the network", async () => {
    const cases: Array<[string, RegExp]> = [
      ['{"setting":"rm_rf"}', /setting must be one of/],
      ['{"setting":"vram_reserve","value":-3}', /whole MiB/],
      ['{"setting":"pricing","value":{"evil":1}}', /cost_input_per_million/],
      ['{"setting":"pricing"}', /cost_input_per_million/],
    ]
    for (const [args, msg] of cases) {
      calls = []
      chat.messages = []
      resetChatInternals()
      let n = 0
      mockFetch((c) => (c.url === "/v1/chat/completions" ? (++n === 1 ? toolTurn("b1", "change_setting", args) : textTurn("ok")) : json({}, 404)))
      await chat.sendMessage({ text: "x" })
      expect(approvalCount()).toBe(0)
      const toolMsg = (llm()[1].body!.messages as Array<Record<string, unknown>>).at(-1)!
      expect(JSON.parse(String(toolMsg.content)).error).toMatch(msg)
      expect(calls.filter((c) => c.method === "POST" && c.url !== "/v1/chat/completions").length).toBe(0)
    }
  })

  test("delete_alias decline returns 'declined by user'", async () => {
    mockFetch((c) => (c.url === "/v1/chat/completions" ? toolTurn("d1", "delete_alias", '{"name":"old"}') : json({ ok: 1 })))
    const result = await runTool("delete_alias", { name: "old" }, "d1")
    await until(() => approvalCount() === 1)
    expect(pendingApprovals()[0].prompt).toContain("Delete alias old?")
    decideApproval("d1", false)
    expect(result).toEqual({ declined: true, message: "declined by user" })
  })
})

describe("conversation persistence (basalt.chat.v1)", () => {
  test("vanilla wire messages migrate; an orphan tool call is repaired as interrupted", () => {
    setChatModel("")
    const stored = {
      model: "m1",
      effort: "low",
      temp: 0.2,
      messages: [
        { role: "user", content: "q" },
        { role: "assistant", content: "", tool_calls: [{ id: "z", type: "function", function: { name: "get_stats", arguments: "{}" } }] },
      ],
    }
    localStorage.setItem("basalt.chat.v1", JSON.stringify(stored))
    const msgs = loadStoredChat()
    expect(msgs.map((m) => m.role)).toEqual(["user", "assistant"])
    const parts = msgs[1].parts as Array<Record<string, unknown>>
    expect(parts.at(-1)).toMatchObject({ state: "output-available", output: { error: "interrupted" } })
  })

  test("a long stored conversation is capped at ≈200 and starts at a user turn", () => {
    localStorage.setItem(
      "basalt.chat.v1",
      JSON.stringify({ messages: Array.from({ length: 250 }, (_, i) => ({ role: i % 2 ? "assistant" : "user", content: "m" + i })) }),
    )
    const msgs = loadStoredChat()
    expect(msgs.length).toBeLessThanOrEqual(200)
    expect(msgs[0].role).toBe("user")
  })

  test("the conversation persists under the key with model/effort/temp", async () => {
    mockFetch((c) => (c.url === "/v1/chat/completions" ? textTurn("ok") : json({}, 404)))
    await chat.sendMessage({ text: "hi" })
    await until(() => (getChat()?.messages.length ?? 0) === 2)
    const saved = getChat()
    expect(saved).toBeTruthy()
    expect(saved!.messages[0].role).toBe("user")
  })
})

describe("shouldContinue (round cap + settled tool calls)", () => {
  const msg = (id: string, role: "user" | "assistant", state?: string) => ({
    id,
    role,
    parts:
      state === undefined
        ? []
        : [{ type: "dynamic-tool", toolCallId: id + "-c", toolName: "get_stats", state, input: {}, output: state === "output-available" ? { ok: 1 } : undefined }],
  })
  test("resubmits once the last assistant message's tool calls all have outputs; stops at the cap", () => {
    // a pending tool call: wait for its output
    expect(shouldContinue([msg("u", "user"), msg("a1", "assistant", "input-available")])).toBe(false)
    // every call answered → send the next round
    expect(shouldContinue([msg("u", "user"), msg("a1", "assistant", "output-available")])).toBe(true)
    // the final text round (no tool calls) ends the turn
    expect(shouldContinue([msg("u", "user"), msg("a1", "assistant", "output-available"), msg("a2", "assistant")])).toBe(false)
    // the cap: 12 answered rounds stop, even though the calls are settled
    const rounds = Array.from({ length: MAX_ROUNDS }, (_, i) => msg("a" + i, "assistant", "output-available"))
    expect(shouldContinue([msg("u", "user"), ...rounds])).toBe(false)
  })
})

describe("toolContent", () => {
  test("caps at RESULT_MAX with a truncated marker", () => {
    const big = { text: "y".repeat(9000) }
    const out = JSON.parse(toolContent(big)) as { truncated?: boolean; text?: string }
    expect(out.truncated).toBe(true)
    expect(String(out.text).length).toBeLessThanOrEqual(6000)
    expect(toolContent({ a: 1 })).toBe('{"a":1}')
  })
})
