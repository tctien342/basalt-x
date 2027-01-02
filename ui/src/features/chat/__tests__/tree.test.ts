// The timeline of calls: under which step and question one stands, what is put together, the sums, and what fits into the closed panel.
import { expect, test } from "bun:test"

import type { Message, ToolCall } from "../store"
import { active, past } from "../trace"
import { failedOf, fitting, placesOf, treeOf, type Node, type Tree } from "../tree"

const ask = (content: string): Message => ({ role: "user", content })
let ids = 0
/** A round of the page's calls: [name, arguments, result, ms]. */
function round(...calls: [string, unknown, string?, number?][]): Message[] {
  const all = calls.map(([name, args]): ToolCall => ({ id: `c${ids++}`, type: "function", function: { name, arguments: JSON.stringify(args) } }))
  return [{ role: "assistant", content: "", tool_calls: all }, ...all.map((c, i): Message => ({ role: "tool", tool_call_id: c.id, content: calls[i][2] ?? "{}", meta: { ms: calls[i][3] ?? 1000 } }))]
}
const todo = (...states: string[]): [string, unknown] => ["todo_write", { items: states.map((state, i) => ({ text: `step ${i + 1}`, state })) }]
const own = (...calls: [string, boolean?, string?][]): Message => ({ role: "assistant", content: "ok", meta: { steps: calls.map(([tool, ok = true, result = "x"], i) => ({ from: 0, to: 0, at_s: i, ms: 500, calls: [{ tool: `internal_${tool}`, args: "{}", ok, result }] })) } })
const get: [string, unknown] = ["get_stats", {}], bad: [string, unknown, string] = ["get_stats", {}, '{"error":"no"}']
const tree = (messages: Message[]): Tree => treeOf(past(messages, []), placesOf(messages))
/** "read", "read x3", "[step 1: read, read!]" */
const say = (nodes: Node[]): string => nodes.map((n) => (n.kind === "row" ? ("told" in n.row ? n.row.told : `${n.row.name}${n.row.doing === "failed" ? "!" : n.row.exit ? `?${n.row.exit}` : ""}`) : n.kind === "same" ? `${n.name} x${n.calls.length}` : `[${n.text} ${n.state ?? ""}${n.sum.calls}/${n.sum.failed}: ${say(n.nodes)}]`)).join(", ")

test("runs of one tool that went well are one node; a failure, an exit code and a word of the page stand alone and part them", () => {
  const t = tree([ask("go"), own(["read"], ["read"], ["read"], ["read", false], ["read"], ["read"], ["bash", true, '{"exit": 3}'], ["bash"], ["bash"], ["bash"], ["bash"])])
  expect(say(t.nodes)).toBe("bash x4, bash?3, read, read, read!, read x3")
  expect(t.sum).toEqual({ calls: 11, failed: 1, seconds: 5.5 })
  const told = round(get, get, get); told.at(-1)!.meta!.told = { why: "remind", text: "x" }
  expect(say(tree([ask("go"), ...told, ...round(get), ...round(get), ...round(get)]).nodes)).toBe("get_stats x3, remind, get_stats x3")
})
test("calls of one round ran together: each has its own time, the sum has that of the round once", () => {
  const t = tree([ask("go"), { role: "assistant", content: "ok", meta: { steps: [{ from: 0, to: 0, at_s: 0, ms: 7000, calls: ['{"path":"a","text":"b","ms":5}', '{"path":"a","text":"\\"ms\\":9}"}', '{"path":"a","ms":15}', '{"ms":6900,"result":{"exit":0}}'].map((result, i) => ({ tool: i < 3 ? "internal_read" : "internal_bash", args: "{}", ok: true, result })) }] } }])
  expect(t.nodes.map((n) => (n.kind === "same" ? n.seconds : n.kind === "row" && "doing" in n.row && n.row.seconds))).toEqual([6.9, 0.02])
  expect(t.sum.seconds).toBe(7)
})
test("a run is the same node when it grows", () => {
  const three = [ask("go"), ...round(get), ...round(get), ...round(get)], keys = [three, [...three, ...round(get)]].map((m) => tree(m).nodes.map((n) => n.key))
  expect([keys[0].length, keys[0]]).toEqual([1, keys[1]])
})
test("under the step that was in progress, the newest first; without a list, and before it, on the line itself", () => {
  const m = [ask("go"), ...round(get), ...round(todo("in_progress", "pending"), ["web_fetch", { url: "https://x.test" }]), ...round(bad), ...round(todo("done", "in_progress")), own(["read"]), ...round(["todo_write", { items: 3 }, '{"error":"items"}'], get)]
  const t = tree(m)
  expect(say(t.nodes)).toBe("[step 2 in_progress2/0: get_stats, read], [step 1 done2/1: get_stats!, web_fetch], get_stats")
  expect(t.sum).toEqual({ calls: 5, failed: 1, seconds: 4.5 })
  // all done, and no step is said to be worked on
  expect(say(tree([...m, ...round(todo("done", "done"), ["web_fetch", { url: "https://x.test" }])]).nodes)).toStartWith("web_fetch, [step 2 done2/0")
})
test("only a step that is not done and failed last is stuck", () => {
  const stuck = (m: Message[]) => tree(m).nodes.map((n) => n.kind === "step" && n.stuck), at = [ask("go"), ...round(todo("in_progress")), ...round(bad)]
  expect([stuck(at), stuck([...at, ...round(get)]), stuck([...at, ...round(todo("done"))])]).toEqual([[true], [false], [false]])
})
test("the newest question that has calls is the line itself, those before it are nodes with their sum", () => {
  const first = [ask("Tidy up\nplease"), ...round(todo("in_progress")), ...round(get), ...round(bad)], m = [...first, { role: "assistant", content: "ok" } as Message, ask("And now")]
  expect([say(tree(m).nodes), tree(m).question]).toEqual(["[step 1 in_progress2/1: get_stats!, get_stats]", "0q"])
  const t = tree([...m, ...round(get)])
  expect([say(t.nodes), t.sum.calls, t.question]).toEqual(["[step 1 in_progress1/0: get_stats], [Tidy up 2/1: [step 1 in_progress2/1: get_stats!, get_stats]]", 1, `${m.length - 1}q`])
  expect(new Set(t.nodes.flatMap((n) => [n.key, ...("nodes" in n ? n.nodes.map((x) => x.key) : [])])).size).toBe(4)
  expect(say(failedOf(tree(m).nodes))).toBe("[step 1 in_progress2/1: get_stats!]")
  expect(failedOf(t.nodes)).toEqual([])        // the sum beside the title is of this question alone
})
test("what is at work stands apart, counts for its step, and no run goes over its place", () => {
  const job = { tool: "internal_bash", args: "{}", ok: true, result: '{"job": "aaaaaa", "status": "running"}' }, read = { tool: "internal_read", args: "{}", ok: true, result: "x" }
  const at = (calls: object[], ms: number | null = 5) => ({ from: 0, to: 0, at_s: 1, ms, calls: calls as never })
  const messages = [ask("go"), ...round(todo("in_progress"))], steps = [at([read, read]), at([job]), at([read, read]), at([{ tool: "internal_python", args: "{}" }], null)]
  const t = treeOf([...active({ messages, steps, began: 0, cards: [], questions: null, busy: true }, [{ id: "aaaaaa", tool: "internal_bash", state: "running", seconds: 2 }]), ...past(messages, [])], placesOf(messages))
  expect([t.now.map((c) => `${c.name} ${c.doing}`), say(t.nodes), t.sum.calls]).toEqual([["python running", "bash background"], "[step 1 in_progress6/0: read, read, read, read]", 6])
})
test("the closed panel takes whole nodes, two lines for those that have two, and opens only what is open", () => {
  const t = tree([ask("go"), ...round(todo("in_progress", "pending")), ...round(bad), ...round(get, ["web_fetch", { url: "https://x.test" }]), ...round(todo("done", "in_progress")), ...round(get, ["web_fetch", { url: "https://x.test" }])]), open = () => true
  const of = (lines: number, isOpen: (n: Node) => boolean = open) => { const f = fitting(t.nodes, lines, isOpen); return [say(f.nodes), f.left, f.cut] }
  expect(of(20)).toEqual([say(t.nodes), 20 - 10, false])
  expect(of(3)).toEqual(["[step 2 in_progress2/0: web_fetch]", 0, true])
  expect(of(9)).toEqual(["[step 2 in_progress2/0: web_fetch, get_stats], [step 1 done3/1: web_fetch, get_stats]", 1, true])
  expect(of(4, () => false)).toEqual([say(t.nodes), 0, false])
})
test("two hundred calls are made into a tree in a moment", () => {
  const m = [ask("go"), ...Array.from({ length: 200 }, (_, i) => (i % 20 ? round(i % 3 ? get : ["web_fetch", { url: "https://x.test" }]) : round(todo(i % 40 ? "done" : "in_progress", "pending")))).flat()]
  tree(m)
  const t0 = performance.now()
  for (let i = 0; i < 20; i++) tree(m)
  expect(tree(m).sum.calls).toBe(190)
  expect((performance.now() - t0) / 20).toBeLessThan(5)
})
