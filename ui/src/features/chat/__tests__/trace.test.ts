import { expect, test } from "bun:test"

import type { Message, ToolCall } from "../store"
import { active, past, type Call, type Row } from "../trace"
import { placesOf, treeOf } from "../tree"

const call = (id: string, name: string, args = "{}"): ToolCall => ({ id, type: "function", function: { name, arguments: args } })
const job = (id: string) => ({ tool: "internal_bash", args: '{"command":"make"}', ok: true, result: JSON.stringify({ job: id, status: "running", note: "later" }).replace(/":/g, '": ') })
/** As they stand in the panel when nothing is put together. */
const traceOf = (now: Row[], before: Row[]): Row[] => { const t = treeOf([...now, ...before], placesOf([])); return [...t.now, ...t.nodes.flatMap((n) => (n.kind === "row" ? [n.row] : []))] }
const say = (r: Row[]) => r.map((x) => ("told" in x ? x.told : `${x.name} ${x.doing}`))

const messages: Message[] = [
  { role: "user", content: "go" },
  { role: "assistant", content: "", tool_calls: [call("a", "todo_write"), call("b", "get_stats"), call("c", "web_fetch", '{"url":"https://x.test"}')] },
  { role: "tool", tool_call_id: "a", content: '{"list":"0 of 2 done"}' },
  { role: "tool", tool_call_id: "b", content: "{}", meta: { ms: 1500 } },
  { role: "tool", tool_call_id: "c", content: '{"error":"no"}', meta: { told: { why: "remind", text: "x" } } },
  { role: "assistant", content: "ok", meta: { steps: [
    { from: 0, to: 0, at_s: 1, ms: 20, calls: [{ tool: "internal_read", args: "{}", ok: true, result: "text" }, job("aaaaaa")], reminded: true },
    { from: 0, to: 0, at_s: 2, ms: 30, calls: [{ tool: "internal_python", args: "{}", ok: false, result: "Traceback" }, job("bbbbbb")] },
    { from: 0, to: 0, at_s: 3, ms: 30, calls: [{ tool: "internal_job", args: '{"job":"bbbbbb"}', ok: false, result: '{"status": "done", "exit": 2}' }] },
  ] } },
]

test("the newest first, without the list and without what only waits for another call", () => {
  expect(say(past(messages, []))).toEqual(["bash failed", "python failed", "remind", "bash ended", "read done", "remind", "web_fetch failed", "get_stats done"])
  expect((past(messages, []).at(-1) as Call).seconds).toBe(1.5)
  expect((past(messages, [])[0] as Call).result).toContain('"exit": 2')
})

test("what is at work comes first: a yes that is waited for, a running one, a job behind them, what is queued", () => {
  const live = { messages: [...messages, { role: "user", content: "x" }, { role: "assistant", content: "", tool_calls: [call("a", "get_stats"), call("b", "list_adapters"), call("c", "delete_alias")] }] as Message[], busy: true, questions: null }
  const jobs = [{ id: "aaaaaa", tool: "internal_bash", state: "running" as const, seconds: 4 }]
  const now = active({ ...live, tool: call("a", "get_stats"), began: 5, cards: [{ id: "c" } as never] }, jobs), all = traceOf(now, past(live.messages, jobs))
  expect(say(all).slice(0, 5)).toEqual(["delete_alias approval", "get_stats running", "bash background", "list_adapters queued", "bash failed"])
  expect((all[1] as Call).since).toBe(5)
  expect(active({ ...live, busy: false, cards: [] }, jobs)).toEqual([])
})

test("where the reply only waited for a job there is no second row, and the job has its end", () => {
  const waited = { ...job("dddddd"), ok: true, result: '{"result":"late"}', job: "dddddd" }, m: Message[] = [messages[0], { role: "assistant", content: "ok", meta: { steps: [{ from: 0, to: 0, at_s: 1, ms: 5000, calls: [job("dddddd")] }, { from: 0, to: 0, at_s: 7, ms: 900, calls: [waited] }] } }]
  const rows = past(m, [])
  expect([say(rows), (rows[0] as Call).result]).toEqual([["bash done"], '{"result":"late"}'])
})

test("steps of the reply that runs", () => {
  const steps = [{ from: 0, to: 0, at_s: 0, ms: 10, calls: [job("cccccc")] }, { from: 0, to: 0, at_s: 2, ms: null, calls: [{ tool: "internal_read", args: "{}" }] }], jobs = [{ id: "cccccc", tool: "internal_bash", state: "running" as const, seconds: 3 }]
  const rows = traceOf(active({ messages: messages.slice(0, 1), steps, began: 1000, cards: [], questions: null, busy: true }, jobs), [])
  expect(say(rows)).toEqual(["read running", "bash background"])
  expect((rows[0] as Call).since).toBe(3000)
  // over while the reply still runs, and no longer known there
  expect(say(active({ messages: [], steps, began: 0, cards: [], questions: null, busy: true }, [{ ...jobs[0], state: "failed" }]))).toEqual(["read running", "bash failed"])
})
