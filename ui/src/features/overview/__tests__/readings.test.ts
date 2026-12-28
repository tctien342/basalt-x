import { expect, test } from "bun:test"

import type { Frame } from "@/app/engine"
import type { JobDetail } from "@/features/train/domain"
import type { Show } from "@/scene/feed"
import { acts, doing, goesOn, last60, messageNow, range, readings, room, smooth, trainingNow, trainingReadings } from "../readings"

const frame = (over: object) => ({ engine: {}, live: { state: "idle", slots: { active: 0, total: 4 } }, requests: [], experts_map: null, gaps: null, ...over }) as unknown as Frame

test("idle shows the last request, and a tiny read does not count as reading speed", () => {
  const f = frame({ requests: [{ decode_tok_s: 80, output_tokens: 200, prompt_tokens: 100, reused: 90, prompt_ms: 1 }, { decode_tok_s: 60, prompt_tokens: 3000, reused: 1000, prompt_ms: 1000 }] })
  const [gen, read] = readings(f)
  expect([gen.value, gen.note, gen.dim]).toEqual(["80.0", "Last answer", true])
  expect(read.value).toBe("2,000")
})
test("the server's own warm start and an answer of a few tokens are no headline", () => {
  const warm = { path: null, time: 990, decode_tok_s: 43.5, output_tokens: 1, prompt_tokens: 9000, reused: 0, prompt_ms: 9000 }
  const said = (...requests: object[]) => { const f = frame({ requests }), [gen, read] = readings(f); return [gen.value, gen.note, read.value, doing(f, 1000).detail] }
  const short = { path: "/v1/messages", time: 940, decode_tok_s: 20, output_tokens: 15, prompt_tokens: 10, reused: 0, prompt_ms: 1 }
  expect(said(warm, short, { ...short, time: 900, decode_tok_s: 60, output_tokens: 16 })).toEqual(["60.0", "Last answer", "–", "Last request 1 min ago"])
  expect(said(warm, short).slice(0, 2)).toEqual(["–", "No answer long enough to tell"])
  expect(said(warm)).toEqual(["–", "Only warm starts lately", "–", "Only warm starts lately"])
  expect(said()[1]).toBe("No request since the start")
})
test("a slot that reads beside a generating one counts as reading now", () => {
  const f = frame({ live: { state: "generating", tok_s: 120, prefill_tok_s_mean: 900, slots: { active: 2, total: 4 } }, slots: [{ state: "decoding" }, { state: "prefill" }] })
  expect(readings(f).slice(0, 2).map((r) => [r.value, r.dim])).toEqual([["120.0", false], ["900", false]])
  expect(readings({ ...f, reading: 2400 })[1]).toMatchObject({ value: "2,400", note: "Now, over the last seconds" })
  expect(acts({ ...f, reading: 2400 })[0]).toMatchObject({ word: "Reading", rate: 2400 / 2500 })
})
test("the words to the picture: what the engine does, and what stands still for it", () => {
  const say = (live: object, slots: object[] = [], over: object = {}) => { const d = doing(frame({ live, slots, ...over }), 1000); return [d.word, d.detail, d.part] }
  const read = { state: "prefill", model: "qwen3.8-flash-next-swift", prompt_tokens: 40_000, prefill_done: 10_000 }, write = { state: "decoding" }
  expect(say({ state: "idle" }, [], { requests: [{ time: 940 }] })).toEqual(["Ready", "Last request 1 min ago", undefined])
  expect(say({ state: "reading" }, [read], { engine: { model: "qwen3.8-flash-next" } })).toEqual(["Reading", "40K tokens for swift, 25%", 0.25])
  expect(say({ state: "generating", queued: 2 }, [write, write])).toEqual(["Writing", "2 answers · 2 waiting", undefined])
  expect(say({ state: "generating" }, [read, write], { engine: { model: "qwen3.8-flash-next" } })[0]).toBe("Reading and writing")
  expect(say({ state: "generating" }, [write, { ...write, held: true }])).toEqual(["Writing", "1 answer · 1 background task stands still", undefined])
  expect(say({ state: "generating" }, [{ ...write, held: true }])[0]).toBe("Standing still")
  expect(say({ state: "loading", load: { percent: 40, kind: "load" } })).toEqual(["Loading", "40% of the model is in place", 0.4])
  expect(say({ state: "asleep" })[0]).toBe("Asleep")
  expect(say({ state: "unloaded" })[0]).toBe("No model")
})
test("no reading yet is a dash", () => { expect(readings(frame({}))[0].value).toBe("–") })
test("room for experts is what each card holds, not the marks of the map", () => {
  expect(room(frame({ engine: { expert_slots: 10703, expert_slots_primary: 4676, expert_total: 10240 } }))).toEqual({ card0: 4676, card1: 6027, total: 10240 })
  expect(room(frame({ engine: { expert_slots: 9446, expert_slots_primary: 3573, expert_total: 24576 }, hardware: { gpus: [{ index: 1, expert_slots: 3180 }, { index: 0, expert_slots: 6266 }] } }))).toEqual({ card0: 3180, card1: 6266, total: 24576 })
  expect(room(frame({}))).toBeNull()
})
test("history keeps the newest reading at the right", () => { const v = last60([1, 2]); expect([v.length, v[57], v[59]]).toEqual([60, null, 2]) })

const show = (job: object, card: Show["card"] = null) => ({ job: { state: "running", pack: false, progress: null, ...job }, card, over: false }) as unknown as Show
const row = (r: ReturnType<typeof readings>[number]) => [r.label, r.value, r.unit ?? "", r.note]
test("a LoRA: its loss with the change since the start, step, speed and time left", () => {
  const got = trainingReadings(show({ progress: { step: 58, total: 168, epoch: 1.4, loss: 1.5, tok_s: 131.4, eta_s: 1500 } }), frame({}), { metrics: { train: [[1, 2.1], [58, 1.5]] } } as unknown as JobDetail).map(row)
  expect(got.slice(0, 3)).toEqual([["Loss", "1.500", "", "Down 0.600 from 2.100 at the start"], ["Step", "58", "of 168", "Pass 2 through the data"], ["Training speed", "131", "tok/s", "Tokens it learns from"]])
  expect(got[3].slice(0, 2)).toEqual(["Time left", "25 min"])
})
test("a pack: names learnt of all, round, and a time that is only a limit", () => {
  const got = trainingReadings(show({ pack: true, progress: { step: 9, total: 41, loss: 0.8, eta_s: 600, names: { all: 36, learnt: 10 } } }), frame({})).map(row)
  expect(got).toEqual([["Names memorised", "10", "of 36", "26 still open"], ["Loss", "0.800", "", "Mean over all names"], ["Round", "9", "of 41", "At most"], ["Time left", "10 min", "", "At most: it ends once all are memorised"]])
})
test("before the first step, and for what a trainer does not send, there is a dash and no number", () => {
  expect(trainingReadings(show({}), frame({})).map((r) => r.value)).toEqual(["–", "–", "–", "–"])
  expect(row(trainingReadings(show({ pack: true, progress: { step: 3, total: 41 } }), frame({}))[0])).toEqual(["Names memorised", "–", "", "Not sent by this trainer"])
})
test("beside the engine its two speeds stay, and a pause has no time left", () => {
  const f = frame({ live: { state: "generating", tok_s: 43, slots: { active: 1, total: 4 } } }), pack = { pack: true, progress: { step: 9, total: 41, eta_s: 600, names: { all: 36, learnt: 10 } } }
  expect(trainingReadings(show(pack, "lent"), f).map((r) => [r.label, r.value])).toEqual([["Generating", "43.0"], ["Reading prompts", "–"], ["Names memorised", "10"], ["Time left", "10 min"]])
  expect(row(trainingReadings(show({ ...pack, state: "paused" }, "engine"), f)[3])).toEqual(["Time left", "–", "", "Paused"])
})
test("the training is what goes on while the engine rests, and stands beside its work", () => {
  const pack = { pack: true, state: "running", progress: { step: 0, tok_s: 150, total: 26, names: { all: 300, learnt: 75 } } }, works = frame({ live: { state: "generating", tok_s: 43, slots: { active: 1, total: 4 } }, slots: [{ state: "decoding", is_processing: true }] })
  const of = (job: object, card: Show["card"], f = frame({})) => { const t = trainingNow(show(job, card), f); return [t.word, t.alone, t.busy, t.part] }
  expect(of(pack, "lent")).toEqual(["Training", true, true, 0.25])
  expect(of(pack, "lent", works)).toEqual(["Training", false, true, 0.25])
  expect(of({ ...pack, progress: {} }, "lent")).toEqual(["Training starts", true, true, 0])
  expect(of({ ...pack, state: "paused" }, "engine").slice(0, 3)).toEqual(["Training paused", true, false])
  expect(trainingNow(show(pack, "lent"), frame({})).detail).toContain("Chats run on card 0")
})
test("what a message does and when a paused training goes on use the server's own settings", () => {
  const night = { start: "", end: "", tz: "", enabled: true, idle_min: 10, resume_after_s: 60 }
  expect(messageNow(night)).toContain("after 10 idle minutes")
  expect(messageNow({ ...night, night_cards: "both" }, true)).toContain("with both after 10 idle minutes")
  expect(goesOn(night)).toBe("Goes on after 60 seconds without a message.")
  expect(goesOn()).toBe("Goes on after a while without a message.")
})
test("a pack in its first round: how far it is, its speed and the time left, before a round is made", () => {
  const first = { pack: true, progress: { step: 0, total: 26, tok_s: 151.7, eta_s: 14000, cards: 1, round: { done: 21000, all: 84000 }, names: { all: 300, learnt: 0 } } }
  expect(trainingReadings(show(first), frame({})).slice(2).map(row)).toEqual([["Round", "1", "of 26", "25% of it done"], ["Time left", "3 h 53 min", "", "At most: it ends once all are memorised"]])
  expect(trainingNow(show(first), frame({})).pace).toBe("152 tok/s on one card")
  const moved = { ...first, progress: { ...first.progress, step: 4, cards: 2, tok_s: 0, eta_s: null } }                // it went over to both cards and has measured nothing yet
  expect(trainingReadings(show(moved), frame({}))[3]).toMatchObject({ value: "–", note: "Known after the first batch" })
  expect(trainingNow(show(moved), frame({})).pace).toBeUndefined()
})

test("the smoothed loss follows, and its axis lies close around the values", () => {
  expect(smooth([2, null, 2])).toEqual([2, 2, 2])
  expect(smooth([2, 1])[1]).toBeCloseTo(1.459, 3)
  const [low, high] = range([1.12, 2.1, null])
  expect([low <= 1.12 && low > 0.7, high >= 2.1 && high < 2.5]).toEqual([true, true])
  expect(range([])).toEqual([0, 1])
})
test("reading and writing are said one by one, each with its own figure", () => {
  const read = { state: "prefill", prompt_tokens: 24000, prefill_done: 12000, model: "m" }, live = { state: "generating", tok_s: 74.4, prefill_tok_s_mean: 2300, slots: { active: 2, total: 4 }, queued: 1 }
  const both = acts(frame({ live, slots: [read, { state: "decoding" }, { state: "idle" }] }))
  expect(both.map((a) => [a.word, a.figure, a.unit, a.part])).toEqual([["Reading", "50%", undefined, 0.5], ["Writing", "74", "tok/s", undefined]])
  expect(both.map((a) => a.detail)).toEqual(["24K tokens for m", "1 answer · 1 waiting"])
  expect(acts(frame({ live: { ...live, queued: 0 }, slots: [read, read] })).map((a) => [a.figure, a.detail])).toEqual([["2,300", "2 prompts"]])
  expect(acts(frame({ live: { state: "loading", load: { percent: 40 } }, slots: [read] })).map((a) => [a.word, a.figure])).toEqual([["Loading", "40%"]])
  expect(acts(frame({})).map((a) => a.word)).toEqual(["Ready"])
})

test("background work is said to be that, also when it is all that runs", () => {
  const own = { state: "decoding", is_processing: true, background: "Knowledge: facts and text" }, of = (...slots: object[]) => frame({ live: { state: "generating", slots: { active: slots.length, total: 4 } }, slots })
  expect([doing(of(own), 1000).detail, acts(of(own), 1000)[0].detail]).toEqual(["1 answer · background work", "1 answer · background work"])
  expect(doing(of(own, { state: "decoding", is_processing: true }), 1000).detail).toBe("2 answers")
  expect(readings(of(own)).at(-1)!.note).toBe("1 of them background work")
})

test("work of the server's own that waits is nobody waiting", () => {
  const queue = [{ background: "Knowledge: facts and text" }, { background: null }]
  expect(doing(frame({ live: { state: "generating", queued: 2, queue, slots: { active: 1, total: 4 } }, slots: [{ state: "decoding", is_processing: true }] }), 1000).detail).toBe("1 answer · 1 waiting")
})
test("the system slot is no conversation: it is not counted, and what it does has its own word", () => {
  const sys = { state: "prefill", system: true, is_processing: true }, slots = { active: 1, total: 6, system: 1 }
  const f = frame({ live: { state: "reading", slots }, slots: [{ state: "idle" }, sys] })
  expect(readings(f)[3]).toMatchObject({ value: "0", unit: "of 5", note: "System slot is deciding" })
  expect(readings(f)[1].dim).toBe(true)
  expect(doing(f).word).toBe("Deciding")
  const beside = frame({ live: { state: "generating", slots: { ...slots, active: 2 } }, slots: [{ state: "decoding", is_processing: true }, sys] })
  expect(acts(beside).map((a) => [a.word, a.detail])).toEqual([["Writing", "1 answer · a decision beside it"]])
})
test("search vectors that are made are a state of their own, and a request goes before them", () => {
  const x = { source: "nextjs", name: "nextjs.org", done: 2136, total: 4823, per_s: 12, waits: null, layers: [16, 48] }
  const f = frame({ live: { state: "idle", slots: { active: 0, total: 4 }, indexing: x } })
  expect(doing(f)).toMatchObject({ word: "Indexing", tone: "index", detail: "nextjs.org, 2,136 of 4,823 · 12 a second" })
  expect(acts(f)[0]).toMatchObject({ word: "Indexing", figure: "2,136", unit: "of 4,823, 12 a second", detail: "nextjs.org" })
  expect(doing(frame({ live: { state: "generating", tok_s: 80, slots: { active: 1, total: 4 }, indexing: { ...x, waits: "a request is running" } }, slots: [{ state: "decoding", is_processing: true }] })).word).toBe("Writing")
  expect(doing(frame({ live: { state: "idle", slots: { active: 0, total: 4 }, indexing: { ...x, waits: "the cards are in use" } } })).word).toBe("Ready")
})
