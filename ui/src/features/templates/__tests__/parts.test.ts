import { expect, test } from "bun:test"

import { rendered, SAMPLES, SOURCE } from "../../../../dev/templates-server"
import { askedFrom, asRequest, idFrom, inOrder, offsetOf, readAsked, whyNot, type Check } from "../domain"
import { latest } from "../latest"
import { cut, turns } from "../turns"

test("only the answer to the newest question is shown, also when an older one comes later", async () => {
  const got: string[] = [], waiting = new Map<string, (v: string) => void>()
  const asker = latest<string, string>((q) => new Promise((done) => { waiting.set(q, done) }), { asking: () => {}, got: (q, a) => got.push(`${q}=${a}`), failed: () => got.push("failed") }, 5)
  asker.now("a"); asker.now("b")
  waiting.get("b")!("2"); await Promise.resolve(); waiting.get("a")!("1"); await new Promise((r) => setTimeout(r, 1))
  expect(got).toEqual(["b=2"])
  // typing: one question for all of it, a moment after the last letter
  asker.ask("c"); asker.ask("cd"); asker.ask("cde")
  await new Promise((r) => setTimeout(r, 20))
  expect([...waiting.keys()]).toEqual(["a", "b", "cde"])
  asker.stop(); waiting.get("cde")!("3"); await new Promise((r) => setTimeout(r, 1))
  expect(got).toEqual(["b=2"])
})

test("a prompt is cut by code points, whole, into its turns", () => {
  const sample = SAMPLES.find((s) => s.id === "emoji")!, r = rendered(SOURCE, sample.request, sample.settings), all = turns(r.prompt, r.segments)
  expect(all.flatMap((t) => t.pieces).map((p) => p.text).join("")).toBe(r.prompt)
  expect(all.map((t) => [t.kind, t.message])).toEqual([["system", null], ["user", 0], ["generation", null]])
  expect(all[1].pieces.find((p) => p.text.includes("😀"))!.text).toBe("Trời hôm nay đẹp quá 😀🌤️, đi đâu chơi?")
  // what the server left out is shown too
  expect(cut("abcdef", [{ from: 1, to: 2, kind: "user", message: 0, line: 3 }, { from: 4, to: 5, kind: "user", message: 0, line: 4 }]).map((p) => [p.kind, p.text])).toEqual([["other", "a"], ["user", "b"], ["other", "cd"], ["user", "e"], ["other", "f"]])
})

test("a turn is called by what it is, and a call and its result are turns of their own", () => {
  const sample = SAMPLES.find((s) => s.id === "calls")!, r = rendered(SOURCE, sample.request, sample.settings)
  expect(turns(r.prompt, r.segments).map((t) => [t.kind, t.message])).toEqual([["system", null], ["user", 0], ["assistant", 1], ["tool_result", 2], ["tool_result", 3], ["generation", null]])
})

test("places of the server's in a text of the page's", () => {
  const text = "ab\n😀xy\nz"
  expect(text.slice(offsetOf(text, 2, 2), offsetOf(text, 2, 3))).toBe("x")
  expect(offsetOf(text, 1, 99)).toBe(2)
  expect(offsetOf(text, 9, 1)).toBe(text.length)
})

test("ids, orders and reasons", () => {
  expect(idFrom("Ngắn gọn, đủ ý!", [])).toBe("ngan-gon-du-y")
  expect(idFrom("Original", [])).toBe("original-2")
  expect(idFrom("a", ["a", "a-2"])).toBe("a-3")
  const c = (id: string, level: Check["level"]) => ({ id, level }) as Check
  expect(inOrder([c("a", "ok"), c("b", "warn"), c("c", "stop"), c("d", "stop")]).map((x) => x.id)).toEqual(["c", "d", "b", "a"])
  expect([whyNot({ fits: true, status: "warn" }), !!whyNot({ fits: false, status: "ok" }), !!whyNot({ fits: true, status: "stop" })]).toEqual(["", true, true])
})

test("a conversation of one's own", () => {
  expect(readAsked('[{"role": "user", "content": "a"}]')).toEqual({ asked: { messages: [{ role: "user", content: "a" }] } })
  expect(readAsked("{")).toHaveProperty("wrong")
  expect(readAsked('{"messages": [{"content": "a"}]}')).toEqual({ wrong: "Message 1 needs a role: system, user, assistant or tool." })
  const chat = [{ role: "user", content: "q", meta: { open: "x" }, files: [1] }, { role: "assistant", content: "", tool_calls: [{ id: "1", function: { name: "f", arguments: "{}" } }], meta: {} }] as never
  expect(askedFrom(chat)).toEqual({ messages: [{ role: "user", content: "q" }, { role: "assistant", content: "", tool_calls: [{ id: "1", type: "function", function: { name: "f", arguments: "{}" } }] }] })
  expect(asRequest({ thinking: false, preserve_thinking: false })).toEqual({ reasoning_effort: "none", chat_template_kwargs: { preserve_thinking: false } })
  expect(asRequest({ thinking: true, effort: "low" })).toEqual({ reasoning_effort: "low" })
})
