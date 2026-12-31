import { describe, expect, it } from "bun:test"

import type { SlotRow } from "@/api/types"
import { conversation, copyable, counts, endedOf, filtered, finishOf, journey, leftByRule, leftOut, parsePartial, readOn, rowState, slotOf, spans, watch, type Rec, type Seen } from "../model"

const rec = (extra: Partial<Rec> = {}): Rec => ({ id: "a1", path: "/v1/responses", model: "m-base", state: "completed", started_at: 1000, ...extra })

describe("a request body that was cut short", () => {
  const whole = JSON.stringify({ model: "m", input: [{ role: "user", content: "say \"hi\" \\ once\né" }, { type: "function_call", name: "shell", arguments: "{\"a\":1}" }], stream: true, n: -1.5e3 }, null, 2)

  it("reads a whole body as JSON.parse does", () => expect(parsePartial(whole)).toEqual(JSON.parse(whole)))

  it("never throws and keeps what came before the cut, wherever it falls", () => {
    for (let n = 0; n <= whole.length; n++) expect(() => parsePartial(whole.slice(0, n))).not.toThrow()
    const cut = parsePartial(whole.slice(0, whole.indexOf("once"))) as { input: { content: string }[] }
    expect(cut.input[0].content).toBe('say "hi" \\ ')
  })

  it("drops an escape the cut fell into", () => {
    expect(parsePartial('["ab\\')).toEqual(["ab"])
    expect(parsePartial('["ab\\u00')).toEqual(["ab"])
    expect(parsePartial('["ab\\\\')).toEqual(["ab\\"])
  })

  it("is used only when the engine says the body was cut", () => {
    const text = whole.slice(0, whole.indexOf("function_call"))
    expect(conversation(text)).toBeNull()
    const c = conversation(text, true)!
    expect(c.cut).toBe(true)
    expect(c.turns.map((t) => t.who)).toEqual(["User"])
  })
})

describe("the conversation", () => {
  const turns = (body: unknown) => conversation(JSON.stringify(body))!.turns.map((t) => [t.kind, t.who, t.name ?? "", t.text])

  it("reads chat completions with tool calls and reasoning", () => {
    expect(turns({ messages: [
      { role: "system", content: "be short" },
      { role: "assistant", content: null, reasoning_content: "hm", tool_calls: [{ function: { name: "ls", arguments: "{\"p\":\".\"}" } }] },
      { role: "tool", content: "a.txt" },
    ] })).toEqual([["text", "System", "", "be short"], ["thinking", "Thinking", "", "hm"], ["call", "Tool call", "ls", '{\n  "p": "."\n}'], ["result", "Result", "", "a.txt"]])
  })

  it("reads Anthropic blocks and names a picture instead of printing it", () => {
    expect(turns({ system: "s", messages: [{ role: "user", content: [{ type: "text", text: "look" }, { type: "image", source: { data: "AAAA" } }, { type: "tool_result", content: [{ type: "text", text: "ok" }] }] }] }))
      .toEqual([["text", "System", "", "s"], ["text", "User", "", "look\n\n[image]"], ["result", "Result", "", "ok"]])
  })

  it("reads Responses items and keeps a call without arguments", () => {
    expect(turns({ instructions: "i", input: [{ type: "reasoning", summary: [{ type: "summary_text", text: "t" }] }, { type: "function_call", name: "now", arguments: "" }, { type: "function_call_output", output: "noon" }] }))
      .toEqual([["text", "System", "", "i"], ["thinking", "Thinking", "", "t"], ["call", "Tool call", "now", ""], ["result", "Result", "", "noon"]])
  })

  it("says what else the client asked for", () => {
    expect(conversation(JSON.stringify({ prompt: "x", max_tokens: 4096, temperature: 0, reasoning: { effort: "high" } }))!.asked).toEqual(["high effort", "up to 4,096 tokens", "temperature 0"])
  })
})

describe("counts, states and the engine's own records", () => {
  it("counts the cached part under every API's names", () => {
    expect(counts(rec({ usage: { input_tokens: 100, output_tokens: 7, input_tokens_details: { cached_tokens: 90 }, output_tokens_details: { reasoning_tokens: 3 } } }))).toMatchObject({ prompt: 100, cached: 90, out: 7, thinking: 3 })
    // Anthropic's input_tokens does not include the cached part
    expect(counts(rec({ usage: { input_tokens: 10, cache_read_input_tokens: 90, output_tokens: 1 } }))).toMatchObject({ prompt: 100, cached: 90 })
  })

  const slot = (extra: Partial<SlotRow>): SlotRow => ({ is_processing: true, model: "m-base", path: "/v1/responses", started: 1000.05, state: "prefill", prompt_tokens: 200, prefill_done: 50, ...extra }) as SlotRow

  it("matches a running request to its slot by model, path and start", () => {
    const running = rec({ state: "queued" }), mine = slot({})
    expect(slotOf(running, [slot({ started: 1000.9 }), mine, slot({ model: "other", started: 1000 })])).toBe(mine)
    expect(slotOf(running, [slot({ started: 1005 })])).toBeUndefined()
    expect(slotOf(rec(), [mine])).toBeUndefined()
    expect(rowState(running, mine).word).toBe("Reading 25%")
    expect(rowState(running, slot({ state: "decoding" })).word).toBe("Generating")
    expect(rowState(running).word).toBe("Waiting")
    expect(rowState(rec({ state: "generating", paused: "hand" }))).toEqual({ word: "Paused", tone: "warn", busy: false })
  })

  it("takes the finish reason from the engine, or from a reply sent as one body", () => {
    const done = rec({ usage: { output_tokens: 5 } })
    const ended = endedOf(done, [{ model: "m-base", path: "/v1/responses", time: 1000.05, output_tokens: 9 }, { model: "m-base", path: "/v1/responses", time: 1000.1, output_tokens: 5, finish: "cancel" }])
    expect(finishOf(done, ended)?.word).toBe("Cancelled")
    expect(rowState(done, undefined, ended).word).toBe("Cancelled")
    expect(finishOf(rec({ response: '{"choices":[{"finish_reason":"length"}]}' }))?.word).toBe("Hit the limit")
    expect(finishOf(rec({ response: '{"choices' }))).toBeNull()
  })

  it("filters by state and by alias, path or id", () => {
    const list = [rec({ model: "m-writer", state: "error" }), rec({ id: "b2", state: "generating" })]
    expect(filtered(list, "failed", "", "m-base").map((r) => r.id)).toEqual(["a1"])
    expect(filtered(list, "running", "", "m-base").map((r) => r.id)).toEqual(["b2"])
    expect(filtered(list, "all", "WRITER", "m-base").map((r) => r.id)).toEqual(["a1"])
    expect(filtered([rec({ id: "q", asked: "Fix the loader" })], "all", "loader").map((r) => r.id)).toEqual(["q"])
  })

  it("copies the answer, else the thinking, else the calls", () => {
    expect(copyable(rec({ output: "o", reasoning: "r" }), "conversation")).toEqual({ what: "answer", text: "o" })
    expect(copyable(rec({ reasoning: "r" }), "conversation")).toEqual({ what: "thinking", text: "r" })
    expect(copyable(rec({ tool_calls: [{ name: "ls", arguments: "{}" }] }), "conversation")).toEqual({ what: "tool calls", text: "ls\n{}" })
    expect(copyable(rec({ input: "i" }), "request")).toEqual({ what: "request", text: "i" })
  })
})

describe("the way through the engine", () => {
  const states = (r: Rec, slot?: object) => journey(r, slot as SlotRow, 1010).map((s) => s.state)
  const live = (extra: Partial<Rec> = {}) => rec({ state: "queued", ...extra })

  it("follows a running request", () => {
    expect(states(live())).toEqual(["now", "next", "next", "next"])
    const reading = journey(live(), { state: "prefill", prompt_tokens: 200, prefill_done: 50 } as SlotRow, 1010)
    expect([reading.map((s) => s.state), reading[1].part]).toEqual([["done", "now", "next", "next"], 0.25])
    expect(states(live({ state: "generating", reasoning: "hm" }))).toEqual(["done", "done", "now", "next"])
    expect(states(live({ state: "generating", reasoning: "hm", output: "a" }))).toEqual(["done", "done", "done", "now"])
    expect(states(live({ state: "generating", output: "a" }))).toEqual(["done", "done", "none", "now"])
  })

  it("says how long each stage took while the request still runs", () => {
    const read = { state: "prefill" } as SlotRow, steps: [number, Rec, SlotRow?][] = [
      [1000, live()], [1002, live(), read], [1006, live({ state: "generating", first_token_s: 5, reasoning: "hm" })], [1009, live({ state: "generating", first_token_s: 5, reasoning: "hm", output: "a" })],
    ]
    const times = (from: number) => {
      let seen: Seen | undefined
      // a look every second, as the page does it
      for (let now = steps[from][0]; now <= 1010; now++) { const [, r, slot] = steps.findLast(([at]) => at <= now)!; seen = watch(seen, r, slot, now, true) }
      return journey(steps[3][1], undefined, 1010, seen).map((s) => [s.seconds, !!s.upTo])
    }
    expect(times(0)).toEqual([[2, false], [3, false], [4, false], [1, false]])
    // whoever opens it late learns the most each can have been, not a wrong time
    expect(times(1)).toEqual([[2, true], [5, true], [4, false], [1, false]])
    expect(times(3)).toEqual([[5, true], [5, true], [4, true], [10, true]])
  })

  it("says no time as exact for a stage it did not see begin", () => {
    const read = { state: "prefill" } as SlotRow
    const after = (looks: [number, Rec, SlotRow | undefined, boolean][]) => {
      const seen = looks.reduce<Seen | undefined>((s, [now, r, slot, known]) => watch(s, r, slot, now, known), undefined), [now, r, slot] = looks.at(-1)!
      return journey(r, slot, now, seen).slice(0, 2).map((s) => [s.seconds, !!s.upTo])
    }
    // the slots came after the first look: it may have been read since the start
    expect(after([[1060, live(), undefined, false]])).toEqual([[null, false], [null, false]])
    expect(after([[1060, live(), undefined, false], [1061, live(), read, true]])).toEqual([[61, true], [61, true]])
    // the tab was hidden while it was read: never "Read 0 s", but the most it can have been since the last look
    const answers = live({ state: "generating", first_token_s: 30, output: "a" })
    expect(after([[1005, live(), undefined, true], [1032, answers, undefined, true]])).toEqual([[30, true], [25, true]])
    // read between two looks close together
    expect(after([[1029, live(), undefined, true], [1031, answers, undefined, true]])).toEqual([[30, false], [1, true]])
  })

  it("says what a finished one took, and nothing the engine did not measure", () => {
    const r = rec({ wallclock_s: 10, first_token_s: 3, output: "a", timings: { prompt_ms: 2000 }, usage: { completion_tokens: 90, completion_tokens_details: { reasoning_tokens: 60 } } })
    expect(journey(r, undefined, 0).map((s) => [s.state, s.seconds, s.tokens])).toEqual([["done", 1, null], ["done", 2, null], ["done", null, 60], ["done", null, 30]])
    expect(spans(r, undefined, 0)).toEqual([["waiting", 1], ["reading", 2], ["writing", 7]])
    expect(spans(rec({ state: "error", wallclock_s: 1 }), undefined, 0)).toEqual([])
    expect(journey(rec({ wallclock_s: 10 }), undefined, 0)[0].seconds).toBeNull()
  })
})

it("a running request is read on from where the page is; an older server's whole record stands for itself", () => {
  const had = { id: "a", input: "{}", output: "so ", reasoning: "hm", state: "generating" } as Rec
  expect(readOn(had, { id: "a", output: "far", reasoning: "", state: "generating" } as Rec)).toMatchObject({ input: "{}", output: "so far", reasoning: "hm" })
  expect(readOn(had, { id: "a", input: "{}", output: "so far", reasoning: "hm" } as Rec).output).toBe("so far")
})

it("what a reply left out: a setting not followed is a warning, copies left out by rule are not, and it goes when the engine takes it back", () => {
  const slot = (left_out: string[]) => ({ left_out }) as unknown as Parameters<typeof leftOut>[0]
  expect([slot(["missed_q2"]), slot(["adaptive_k", "missed_q2"]), slot([])].map((s) => [leftOut(s), leftByRule(s)])).toEqual([
    ["Not applied: the 2-bit copies while it ran alone or looped", true],
    ["Not applied: experts for each word, the 2-bit copies while it ran alone or looped", false],
    ["", true],
  ])
})
