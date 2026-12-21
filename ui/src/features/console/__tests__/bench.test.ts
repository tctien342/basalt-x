/**
 * The bench math (plan Task 8): test_web_bench.cjs's assertions ported —
 * the fixed order, the bench.sh payloads, the seeded filler, report() math,
 * timings and rows — plus the result store.
 */
import { afterEach, describe, expect, it } from "bun:test"

import {
  BENCH_ORDER,
  BENCH_STORAGE_KEY,
  benchBody,
  benchFiller,
  benchFmt,
  benchPayload,
  benchPrefillPayload,
  benchRow,
  benchSpec,
  benchTimings,
  readBenchResult,
  saveBenchResult,
  type BenchResult,
} from "@/features/console/bench"

describe("bench fixtures", () => {
  it("keeps the fixed order: the drafter carries state across requests", () => {
    expect([...BENCH_ORDER]).toEqual(["conv", "struct", "prose", "prefill"])
  })

  it("builds bench.sh's payloads byte for byte", () => {
    expect(benchPayload("conv", "m")).toEqual({
      model: "m",
      messages: [
        {
          role: "user",
          content:
            "Explain how a B-tree differs from an LSM tree, with a worked example of each. About 600 words.",
        },
      ],
      max_tokens: 1200,
      temperature: 0.6,
      chat_template_kwargs: { enable_thinking: false },
    })
    expect(benchPayload("prose", "m")).toEqual({
      model: "m",
      messages: [{ role: "user", content: "Write an essay on the Odyssey." }],
      max_tokens: 1200,
      temperature: 0.6,
      chat_template_kwargs: { enable_thinking: false },
    })
    const st = benchPayload("struct", "m")
    expect(st.messages[0].content).toBe(
      'Output a JSON array of 200 objects, no prose, no fence. Keys in order: "id" (1..200), "name" ("item_"+id), "category" (cycle alpha,beta,gamma,delta), "value" (id*7), "active" (true if id even), "tags" (["t1","t2"]). Start with [ end with ].',
    )
    expect(st.max_tokens).toBe(8192)
    expect(st.temperature).toBe(0)
    expect(st.chat_template_kwargs).toEqual({ enable_thinking: false })
  })

  it("the prefill filler is deterministic, plain ASCII and exactly sized", () => {
    const f = benchFiller()
    expect(f.length).toBe(32700)
    expect(f).toBe(benchFiller())
    expect(/^[\x09\x0a\x20-\x7e]+$/.test(f)).toBe(true)
  })

  it("the prefill payload carries the nonce first and the question last", () => {
    const p = benchPrefillPayload("m", 1234567)
    const content = p.messages[0].content
    expect(content.startsWith("Document 1234567:\n")).toBe(true)
    expect(content.endsWith("\n\nIn one sentence, what is this document?")).toBe(true)
    expect(content.length).toBe(
      "Document 1234567:\n".length + 32700 + "\n\nIn one sentence, what is this document?".length,
    )
    expect(p.max_tokens).toBe(32)
    expect(p.temperature).toBe(0)
    expect(p.chat_template_kwargs).toEqual({ enable_thinking: false })
    expect(p.model).toBe("m")
    expect(benchPrefillPayload("m", 1).messages[0].content).not.toBe(
      benchPrefillPayload("m", 2).messages[0].content, // the nonce defeats the prompt cache
    )
  })

  it("benchBody routes prefill to the prefill payload", () => {
    expect(benchBody("prefill", "m", 5)).toEqual(benchPrefillPayload("m", 5))
    expect(benchBody("conv", "m", 5)).toEqual(benchPayload("conv", "m"))
  })
})

describe("bench report math", () => {
  it("acceptance and len = n / (n - accepted); omitted without draft counters", () => {
    const sp = benchSpec(1000, 400, 300)
    expect(sp).not.toBeNull()
    expect(Math.abs((sp as { acc: number }).acc - 75)).toBeLessThan(1e-9)
    expect(Math.abs((sp as { len: number }).len - 1000 / 700)).toBeLessThan(1e-9)
    expect(benchSpec(1000, 0, 0)).toBeNull()
    expect(benchSpec(100, 50, 100)).toBeNull()
  })

  it("timings: the server's when present", () => {
    const T = benchTimings(
      {
        timings: {
          predicted_n: 7230,
          predicted_per_second: 250.5,
          prompt_n: 40,
          prompt_per_second: 900,
          draft_n: 5000,
          draft_n_accepted: 4000,
        },
        usage: { completion_tokens: 7230, prompt_tokens: 40 },
      },
      30000,
    )
    expect(T).not.toBeNull()
    expect(T?.n).toBe(7230)
    expect(T?.tps).toBe(250.5)
    expect(T?.est).toBe(false)
    expect(Math.abs((T?.spec?.acc ?? 0) - 80)).toBeLessThan(1e-9)
    expect(Math.abs((T?.spec?.len ?? 0) - 7230 / 3230)).toBeLessThan(1e-9)
    expect(benchRow("struct", T!)).toEqual({ tps: 250.5, n: 7230, acc: T?.spec?.acc, len: T?.spec?.len, est: false })
    expect(benchRow("prefill", T!)).toEqual({ tps: 900, n: 40, est: false })
  })

  it("no draft counters, no spec", () => {
    expect(
      benchTimings({ timings: { predicted_n: 10, predicted_per_second: 5, prompt_n: 3, prompt_per_second: 9 } }, 1000)
        ?.spec,
    ).toBeNull()
  })

  it("fallback: usage over the wall clock, marked estimated", () => {
    const E = benchTimings({ usage: { completion_tokens: 600, prompt_tokens: 16000 } }, 4000)
    expect(E?.est).toBe(true)
    expect(E?.n).toBe(600)
    expect(E?.tps).toBe(150)
    expect(E?.promptN).toBe(16000)
    expect(E?.promptTps).toBe(4000)
    expect(E?.spec).toBeNull()
  })

  it("a timings block with a null rate falls back per field", () => {
    const P = benchTimings(
      { timings: { predicted_n: 100, predicted_per_second: null, prompt_n: 20, prompt_per_second: 50 }, usage: {} },
      2000,
    )
    expect(P?.tps).toBe(50)
    expect(P?.promptTps).toBe(50)
    expect(P?.est).toBe(true)
    expect(benchTimings({}, 1000)).toBeNull()
  })

  it("benchFmt reads missing as a dash", () => {
    expect(benchFmt(null)).toBe("-")
    expect(benchFmt(1234.5, 1)).toBe("1,234.5")
    expect(benchFmt(900)).toBe("900")
  })
})

describe("the result store (basalt.bench)", () => {
  afterEach(() => {
    sessionStorage.clear()
  })

  it("saves and reads a pass; unreadable storage reads null", () => {
    const result: BenchResult = {
      model: "m",
      gpu: "g",
      cpu: "c",
      build: "b",
      rows: {
        conv: { tps: 1, n: 2, est: false, acc: null, len: null },
        struct: { tps: 3, n: 4, est: false, acc: null, len: null },
        prose: { tps: 5, n: 6, est: false, acc: null, len: null },
        prefill: { tps: 7, n: 8, est: false },
      },
      at: 123,
    }
    saveBenchResult(result)
    expect(sessionStorage.getItem(BENCH_STORAGE_KEY)).toBe(JSON.stringify(result))
    expect(readBenchResult()).toEqual(result)
    sessionStorage.setItem(BENCH_STORAGE_KEY, "{oops")
    expect(readBenchResult()).toBeNull()
  })
})