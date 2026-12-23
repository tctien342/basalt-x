// The dataset tools against a fake server: what the card says, what is sent, what comes back.
import { afterEach, beforeEach, expect, test } from "bun:test"

import { FOLLOW, runTool, type Change, type Obj } from "../tools"
import { toolLine } from "../words"

const SHA = "b".repeat(40)
type Sent = { url: string; method: string; body: any }
const real = globalThis.fetch, pace = { ...FOLLOW }
let seen: Sent[] = []
const json = (o: unknown, status = 200) => new Response(JSON.stringify(o), { status })
function serve(net: (r: Sent) => Response) {
  globalThis.fetch = (async (url: string, init: RequestInit = {}) => {
    const r = { url, method: init.method ?? "GET", body: init.body ? JSON.parse(init.body as string) : null }
    seen.push(r)
    return net(r)
  }) as typeof fetch
}
beforeEach(() => { seen = []; localStorage.clear(); FOLLOW.everyMs = 1; FOLLOW.forMs = 1000 })
afterEach(() => { globalThis.fetch = real; Object.assign(FOLLOW, pace) })
const run = async (name: string, args: Obj, yes = true) => {
  const cards: Change[] = []
  const result = (await runTool(name, JSON.stringify(args), { approve: async (c) => { cards.push(c); return yes } })) as any
  return { result, cards }
}

const PEOPLE = { repo: "o/people", revision: SHA, config: "default", split: "train", mapping: { user: "q", assistant: "a" }, limit: 500, filters: { language: "vi", min_chars: 40 },
  licence: "apache-2.0", origin: { kind: "human", models: [], quote: "written by volunteers", claude: null }, available: 14000, bytes: 3 << 20, files: [1, 1] }
const GPT = { ...PEOPLE, repo: "o/gpt", filters: {}, licence: null, origin: { kind: "model", models: ["gpt-4"], quote: "GPT-4 completions", claude: "named" }, available: null, files: [1, 3], bytes: 5 << 20 }
const PLAN = { job: null, name: "Tone", about: "Be kind", sources: [PEOPLE, GPT], written: 1, eval_share: 0.1 }
const ASK = { name: "Tone", about: "Be kind", sources: [{ repo: "o/people", limit: 500 }, { repo: "o/gpt" }], rows: [{ user: "u", assistant: "a" }] }
const JOB = { id: "t-1", name: "Tone", state: "ready", data: { source: "mix", rows: 900, train: 800, eval: 90, synthetic: 1, tokens: 5000, histogram: [[128, 890]], issues: [{ message: "duplicate", count: 10 }],
  sources: [{ ...PEOPLE, read: 700, kept: 500, dropped: { "answer too short": 200 }, train: 450, eval: 50 }, { ...GPT, train: 350, eval: 40 }],
  preview: [{ source: 0, messages: [{ role: "user", content: "x".repeat(900) }, { role: "assistant", content: "fine" }] }] } }

test("a set: checked first, one card with sources, licences and origins, the pinned request, then the counts", async () => {
  let polls = 0
  serve((r) => r.url === "/v1/train/sets/plan" ? json(PLAN) : r.url === "/v1/train/sets" ? json({ id: "t-1", state: "preparing" }, 202)
    : r.url === "/v1/train/jobs/t-1" ? json(polls++ ? JOB : { ...JOB, state: "preparing" }) : json({}, 404))
  const { result, cards } = await run("create_training_set", ASK)
  expect(cards).toHaveLength(1)
  expect(cards[0].what).toBe("Make training job Tone with rows from 2 datasets, at most 8 MiB to download. 10% is held back to check. Training does not start.")
  expect(cards[0].details).toEqual([
    "o/people: up to 500 rows of 14,000, only in vi, answers of at least 40 characters; licence apache-2.0; written by people, its card says; revision bbbbbbbb",
    "o/gpt: up to 500 rows; licence not stated; made by gpt-4, its card says; its card mentions Claude, check that no rows are from it; only the first 1 of its 3 files are read; revision bbbbbbbb",
    "1 row written by the model in this chat",
  ])
  const sent = seen.find((r) => r.url === "/v1/train/sets")!
  expect(sent.body).toEqual(cards[0].body)
  expect(sent.body.sources[1]).toEqual({ repo: "o/gpt", revision: SHA, config: "default", split: "train", mapping: GPT.mapping, limit: 500, filters: {} })
  expect(sent.body.rows).toEqual(ASK.rows)
  expect(seen.some((r) => r.url.endsWith("/start"))).toBe(false)
  expect(result).toMatchObject({ ok: true, id: "t-1", state: "ready", data: { train: 800, eval: 90, histogram: [[128, 890]] } })
  expect(result.data.sources[0]).toMatchObject({ dropped: { "answer too short": 200 }, licence: "apache-2.0", origin: "written by people, its card says" })
  expect(result.data.examples[0][1]).toBe("assistant: fine")
  expect(result.data.examples[0][0].length).toBeLessThan(260)
  expect(toolLine("create_training_set", JSON.stringify(ASK), result).text).toBe("Made training set Tone with 890 rows")
})

test("a refused source never reaches a card; a declined card sends nothing; a failed preparation says why", async () => {
  serve(() => json({ errors: { "sources[1]": "o/x is refused: its card says it was made with Claude" }, error: { message: "m" } }, 400))
  const refused = await run("create_training_set", ASK)
  expect([refused.cards.length, refused.result.errors]).toEqual([0, ["sources[1]: o/x is refused: its card says it was made with Claude"]])
  expect(toolLine("create_training_set", JSON.stringify(ASK), refused.result).text).toContain("Could not make training set Tone: sources[1]")

  seen = []
  serve((r) => (r.url === "/v1/train/sets/plan" ? json({ ...PLAN, job: "t-1" }) : json({}, 500)))
  const declined = await run("create_training_set", { ...ASK, job: "t-1" }, false)
  expect(declined.cards[0].what).toStartWith("Replace the data of training job Tone")
  expect([declined.result.declined, seen.length]).toEqual([true, 1])

  serve((r) => r.url === "/v1/train/sets/plan" ? json(PLAN) : r.url === "/v1/train/sets" ? json({ id: "t-1" }, 202) : json({ ...JOB, state: "draft", why: "o/gpt: no column a" }))
  expect((await run("create_training_set", ASK)).result).toMatchObject({ ok: false, id: "t-1", error: "o/gpt: no column a" })
})

test("search and inspect pass on what the server found; a job's data can be read back", async () => {
  serve((r) => r.url === "/v1/train/data/search" ? json({ datasets: [{ repo: "o/people", reads: "yes" }] })
    : r.url === "/v1/train/data/inspect" ? json({ repo: "o/people", columns: ["q", "a"], origin: PEOPLE.origin, preview: Array.from({ length: 20 }, () => ({ q: "y".repeat(5000), a: 1 })) }) : json(JOB))
  const found = (await run("search_datasets", { query: "chat", language: "vi", limit: 5, other: 1 })).result
  expect([seen[0].body, found.datasets.length]).toEqual([{ query: "chat", language: "vi", limit: 5 }, 1])
  const looked = (await run("inspect_dataset", { repo: "o/people" })).result
  expect([looked.preview.length, looked.preview[0][1], looked.origin.kind]).toEqual([4, "a: 1", "human"])
  expect((await run("inspect_dataset", { repo: "../x" })).result.error).toContain("owner/name")
  const read = (await run("read_training_job", { id: "t-1" })).result
  expect([read.data.sources.length, read.data.issues[0].count, read.data.examples[0][1]]).toEqual([2, 10, "assistant: fine"])
})
