import { expect, it } from "bun:test"

import type { PrivateStep, SessionTurn } from "@/api/types"
import { waitingOf } from "@/lib/waiting"
import { done } from "../model"
import { gist, inView, marksOf, merged, pieces, since, spent, spoken, stepsOf } from "../trace"

const step = (at_s: number, ms: number | null, from: number | null, to: number | null, more: object = {}): PrivateStep => ({ at_s, ms, from, to, calls: [{ tool: "internal_bash", args: '{"command":"ls"}', ok: true, result: "a" }], ...more })
const turn = (id: string, started_at: number, more: Partial<SessionTurn> = {}): SessionTurn => ({ id, model: "m", path: "/v1/chat/completions", state: "completed", started_at, finished_at: started_at + 5, wallclock_s: 5, first_token_s: 1, wrote_s: 4,
  timings: { prompt_ms: 600 }, usage: { prompt_tokens: 100, completion_tokens: 20 }, fresh: [], before: 0, steps: [], reasoning: "", output: "", tool_calls: [], ...more })

it("takes the waiting line out of the thinking and says what it waits for", () => {
  expect(waitingOf("Hm.\n\n⏳ Writing a tool call ···· Running bash: python3 bench.py ··· 1 min 30 s ··")).toEqual({ rest: "Hm.", now: "Running bash: python3 bench.py" })
  expect(waitingOf("Hm.\n\n⏳ Running a tool ···\n\n\n**🧮 Tools** · 1/1 ok")).toEqual({ rest: "Hm.\n\n**🧮 Tools** · 1/1 ok", now: null })
  expect(waitingOf("⏳ is an hourglass")).toEqual({ rest: "⏳ is an hourglass", now: null })
})

it("puts each private call where it was made, with the time of the thinking around it", () => {
  const text = "First.[A]Then.\n\n⏳ Running a tool ···\n[B]So.", a = text.indexOf("[A]"), b = text.indexOf("[B]")
  const got = pieces({ reasoning: text, steps: [step(2, 500, a, a + 3), step(3, 1000, b, b + 3)], first_token_s: 1, wrote_s: 6, wallclock_s: 7 })
  expect(got.map((p) => (p.kind === "own" ? p.record : [p.text, p.seconds]))).toEqual([["First.", 1], "[A]", ["Then.", 0.5], "[B]", ["So.", 2]])
  // it runs now, or its text was cut off: at the end
  expect(pieces({ reasoning: "First.", steps: [step(2, null, null, null)], first_token_s: 1, wrote_s: null, wallclock_s: null }).map((p) => p.kind)).toEqual(["thinking", "own"])
})

it("gives the client's results to the calls of the request before", () => {
  const call = (id: string, name: string) => ({ id, name, arguments: "{}" })
  const steps = stepsOf([
    turn("a", 100, { fresh: [{ role: "user", text: "Do it" }], tool_calls: [call("1", "read"), call("2", "bash")] }),
    turn("b", 108, { fresh: [{ role: "tool", text: "two", id: "2" }, { role: "tool", text: "one", id: "1" }], reasoning: "ok", output: "Done.", before: 2 }),
    turn("c", 200, { state: "generating", finished_at: null, wallclock_s: null, wrote_s: null, fresh: [{ role: "user", text: "More" }], reasoning: "so" }),
  ])
  expect(steps.map((s) => s.kind)).toEqual(["user", "read", "client", "client", "read", "thinking", "answer", "user", "read", "thinking"])
  expect(steps.filter((s) => s.kind === "client").map((s) => [s.result?.text, s.seconds, s.waits])).toEqual([["one", 3, false], ["two", 3, false]])
  expect(steps.at(-1)).toMatchObject({ kind: "thinking", live: true })
  expect(steps.filter((s) => inView(s, "talk")).map((s) => s.kind)).toEqual(["user", "answer", "user"])
  expect(stepsOf([turn("a", 1, { tool_calls: [call("1", "read")] })]).at(-1)).toMatchObject({ kind: "client", waits: true })
})

it("says who took the time, without the time a person thought", () => {
  const got = spent([turn("a", 100, { steps: [step(2, 1000, null, null)] }), turn("b", 107, { fresh: [{ role: "tool", text: "x" }] }), turn("c", 900, { fresh: [{ role: "user", text: "x" }] })], 1000)
  expect(Object.fromEntries(Object.entries(got).map(([k, v]) => [k, Math.round(v * 10) / 10]))).toEqual({ waited: 1.2, read: 1.8, wrote: 11, own: 1, client: 2 })
})

it("asks again only from the first request that still runs", () => {
  const a = turn("a", 1), b = turn("b", 2, { state: "generating" }), c = turn("c", 3)
  expect([since([a, c]), since([a, b, c]), since([b]), since([])]).toEqual([3, 1, 0, 0])
  expect(merged([a, b], [turn("b", 2), c]).map((t) => [t.id, t.state])).toEqual([["a", "completed"], ["b", "completed"], ["c", "completed"]])
  const over = step(1, 5, 0, 3)
  expect(done([over, step(2, null, null, null), over])).toEqual([over])
})

it("says in a few words what a call was asked, and what a person wrote", () => {
  expect(gist('{"timeout_s":5,"command":"ls -la\\n  /tmp"}')).toBe("ls -la /tmp")
  expect(gist('{"args":{"path":"a.py"}}')).toBe("a.py")
  expect(gist("not json")).toBe("not json")
  expect(spoken("<system-reminder>x</system-reminder>\nFix it")).toEqual({ said: "Fix it", added: "<system-reminder>x</system-reminder>" })
  expect(spoken("<system-reminder>x</system-reminder>").said).toContain("x")
})

it("has a square for every step and call, and the reading of a prompt in that of the model", () => {
  const two = step(2, 5, null, null, { calls: [{ tool: "internal_bash", args: '{"command":"ls"}', ok: true }, { tool: "internal_read", args: "{}", ok: false }] })
  const got = marksOf(stepsOf([turn("a", 1, { fresh: [{ role: "user", text: "Hi" }], reasoning: "hm", steps: [two], output: "Yes" }), turn("b", 9, { tool_calls: [{ id: "1", name: "edit", arguments: "{}" }] }), turn("c", 20, { state: "generating" })]))
  expect(got.map((m) => [m.lane, m.look, m.read])).toEqual([[0, "user", false], [1, "thinking", true], [2, "own", false], [2, "failed", false], [1, "answer", false], [1, "read", false], [2, "client", false], [1, "read", false]])
  expect(new Set(got.map((m) => m.key)).size).toBe(got.length)
  expect(got[2]).toMatchObject({ label: "On the engine: bash ls", ids: got[3].ids })
})
