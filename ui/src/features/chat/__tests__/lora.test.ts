// The LoRA tools against a fake engine and a fake Hugging Face.
import { afterEach, beforeEach, expect, test } from "bun:test"

import { cardText, verdict } from "../hub"
import { createChat } from "../store"
import { FOLLOW, runTool, toolContent, type Change, type Obj } from "../tools"
import { toolLine } from "../words"

const SHA = "a".repeat(40), HUB = "https://huggingface.co"
type Sent = { url: string; method: string; body: any; init: RequestInit }
type Net = (r: Sent) => Response | Promise<Response>

const real = globalThis.fetch, pace = { ...FOLLOW }
let seen: Sent[] = []
function serve(net: Net) {
  globalThis.fetch = (async (url: string, init: RequestInit = {}) => {
    const r = { url, method: init.method ?? "GET", body: init.body ? JSON.parse(init.body as string) : null, init }
    seen.push(r)
    return net(r)
  }) as typeof fetch
}
beforeEach(() => { seen = []; localStorage.clear(); sessionStorage.setItem("basalt.key", "sekret"); FOLLOW.everyMs = 1; FOLLOW.forMs = 1000 })
afterEach(() => { globalThis.fetch = real; Object.assign(FOLLOW, pace) })

const json = (o: unknown, status = 200) => new Response(JSON.stringify(o), { status })
const posts = () => seen.filter((r) => r.method === "POST")

/** A safetensors file's first bytes for these tensors, served by Range. */
function safetensors(names: string[], range: string, length?: number): Response {
  const body = new TextEncoder().encode(JSON.stringify(Object.fromEntries(names.map((n) => [n, { dtype: "F32", shape: [1], data_offsets: [0, 4] }]))))
  if (range === "bytes=0-7") {
    const first = new Uint8Array(8)
    new DataView(first.buffer).setBigUint64(0, BigInt(length ?? body.length), true)
    return new Response(first, { status: 206 })
  }
  return new Response(body, { status: 206 })
}
const layer = (rest: string) => [`base_model.model.model.language_model.layers.0.${rest}.lora_A.weight`, `base_model.model.model.language_model.layers.0.${rest}.lora_B.weight`]
const GOOD = [...layer("self_attn.q_proj"), "base_model.model.lm_head.lora_A.weight", "base_model.model.lm_head.lora_B.weight"]

interface Repo { files: string[]; config?: Obj; tensors?: string[]; length?: number; card?: string }
const CONFIG = { peft_type: "LORA", r: 16, lora_alpha: 16, bias: "none", target_modules: ["q_proj", "lm_head"], use_dora: false, modules_to_save: null, loftq_config: {} }
const PEFT = ["adapter_config.json", "adapter_model.safetensors", "README.md"]
/** Hugging Face for these repositories. */
const hub = (repos: Record<string, Repo>): Net => (r) => {
  const url = r.url.slice(HUB.length)
  const info = (id: string) => ({ id, sha: SHA, downloads: 5, likes: 2, lastModified: "2026-12-01T10:00:00Z", tags: ["license:mit"], siblings: repos[id].files.map((f) => ({ rfilename: f, size: 2 << 20 })) })
  if (url.startsWith("/api/models?")) return json(Object.keys(repos).map(info))
  const api = /^\/api\/models\/([^/?]+\/[^/?]+)/.exec(url)
  if (api) return repos[api[1]] ? json(info(api[1])) : json({}, 404)
  const file = /^\/([^/]+\/[^/]+)\/resolve\/[0-9a-f]{40}\/(.+)$/.exec(url)!
  const repo = repos[file[1]]
  if (file[2].endsWith("adapter_config.json")) return json(repo.config ?? CONFIG)
  if (file[2].endsWith("adapter_model.safetensors")) return safetensors(repo.tensors ?? GOOD, (r.init.headers as Record<string, string>).Range, repo.length)
  return new Response(repo.card ?? "# Card")
}

const ROW = { id: "polish", status: "live", kind: "lora", about: "old words", strength: 0.5, bits: 16, bits_choice: true, seated: true, source: { repo: "o/Good" }, aliases: ["m-polish", "m-mix"] }
/** The engine's library; `after` is its operation and rows once a change was posted. */
function engine(repos: Record<string, Repo>, post: (r: Sent) => Response = () => json({ operation: { id: 7, state: "running" } }, 202), after: { operation?: Obj; adapters?: Obj[] } = {}): Net {
  const h = hub(repos)
  let posted = false
  return (r) => {
    if (r.url.startsWith(HUB)) return h(r)
    if (r.method === "POST") { const got = post(r); posted ||= got.ok; return got }
    return json({ base_repo: "Qwen/Qwen4-35B-A3B", adapters: posted ? after.adapters ?? [ROW] : [ROW], operation: posted ? after.operation ?? { id: 7, state: "done" } : null })
  }
}
const run = async (name: string, args: Obj, approve: (c: Change) => boolean = () => true, signal?: AbortSignal) => {
  const cards: Change[] = []
  const result = (await runTool(name, JSON.stringify(args), { signal, approve: async (c) => { cards.push(c); return approve(c) } })) as any
  return { result, cards }
}

test("search: yes, no, check, installed; Hugging Face gets no key and no referrer", async () => {
  serve(engine({
    "o/Good": { files: PEFT },
    "o/Mhc": { files: PEFT, tensors: [...GOOD, ...layer("attn_hyper_connection.input_mix_weight_up"), ...layer("self_attn.indexer.index_qk_proj")] },
    "o/Dora": { files: PEFT, config: { ...CONFIG, use_dora: true } },
    "o/Experts": { files: PEFT, config: { ...CONFIG, target_parameters: ["mlp.experts.down_proj"] }, tensors: layer("mlp.experts") },
    "o/Gguf": { files: ["x-lora.gguf"] },
    "o/Many": { files: ["a/adapter_config.json", "a/adapter_model.safetensors", "b/adapter_config.json", "b/adapter_model.safetensors"] },
    "o/Empty": { files: ["README.md"] },
  }))
  const { result } = await run("search_loras", { query: "fix", limit: 99 })
  expect(Object.fromEntries(result.loras.map((x: any) => [x.repo, x.runs]))).toEqual({
    "o/Good": "yes", "o/Mhc": "no", "o/Dora": "no", "o/Experts": "check", "o/Gguf": "check", "o/Many": "check", "o/Empty": "no",
  })
  expect(result.loras[0]).toMatchObject({ installed: "polish", license: "mit", updated: "2026-12-01", revision: SHA, downloads: 5, likes: 2 })
  expect(result.loras[1]).toMatchObject({ installed: null, reason: "the engine does not have attn_hyper_connection.input_mix_weight_up, self_attn.indexer.index_qk_proj" })
  const out = seen.filter((r) => r.url.startsWith(HUB))
  expect(out[0].url).toBe(`${HUB}/api/models?filter=base_model:adapter:Qwen/Qwen4-35B-A3B&search=fix&sort=downloads&direction=-1&limit=20&full=true`)
  expect(out.every((r) => r.init.credentials === "omit" && r.init.referrerPolicy === "no-referrer" && !(r.init.headers as any)?.Authorization)).toBe(true)
})

test("search asks for the adapters of the base the registry names, and says so when it names none", async () => {
  serve((r) => (r.url.startsWith(HUB) ? json([]) : json({ base_repo: "Qwen/Qwen3.8-Flash-Next", adapters: [] })))
  await run("search_loras", {})
  expect(seen.find((r) => r.url.startsWith(HUB))!.url).toContain("filter=base_model:adapter:Qwen/Qwen3.8-Flash-Next&")
  serve((r) => (r.url.startsWith(HUB) ? json([]) : json({ adapters: [] })))
  expect((await run("search_loras", {})).result.error).toContain("no base model")
})

test("the verdict follows the engine's lists", () => {
  const header = (names: string[]) => Object.fromEntries(names.map((n) => [n, { dtype: "BF16" }]))
  expect(verdict(CONFIG, header(GOOD)).runs).toBe("yes")
  expect(verdict(CONFIG, header(layer("linear_attn.q_proj"))).runs).toBe("no")          // the block has to fit the module
  expect(verdict({ ...CONFIG, modules_to_save: ["lm_head"] }, header(GOOD)).reason).toBe("config sets modules_to_save")
  expect(verdict(CONFIG, header(layer("mlp.gate"))).reason).toBe("the engine does not have mlp.gate")
  expect(verdict(CONFIG, header(layer("mlp.experts"))).runs).toBe("no")                  // experts need target_parameters
  expect(verdict({ ...CONFIG, target_modules: ["in_proj_q"] }, null).runs).toBe("no")
  expect(verdict({ ...CONFIG, target_modules: ["up_proj", "model.layers.3.self_attn.q_proj"] }, null, "unread")).toEqual({ runs: "check", reason: "unread" })
})

test("inspect: one adapter in a folder, several adapters, a header too big, the network gone", async () => {
  serve(engine({
    "o/Sub": { files: ["README.md", "peft/adapter_config.json", "peft/adapter_model.safetensors", "sub.gguf"], card: "---\nlicense: mit\n---\n# Sub\nUse strength 0.8." },
    "o/Many": { files: ["a/adapter_config.json", "a/adapter_model.safetensors", "b/adapter_config.json", "b/adapter_model.safetensors"] },
    "o/Huge": { files: PEFT, length: 9 << 20 },
  }))
  const sub = (await run("inspect_lora", { repo: "o/Sub" })).result
  expect(sub).toMatchObject({ revision: SHA, subfolder: "peft", runs: "yes", size_mib: 2, rank: 16, alpha: 16, use_dora: false, installed: null, card: "# Sub\nUse strength 0.8." })
  expect(sub.choices).toEqual([{ subfolder: "peft" }, { subfolder: "", file: "sub.gguf", size_mib: 2 }])
  expect(sub.modules).toEqual(["self_attn.q_proj×1", "lm_head×1"])

  const many = (await run("inspect_lora", { repo: "o/Many" })).result
  expect([many.runs, many.choices.length, many.subfolder]).toEqual(["check", 2, undefined])
  expect((await run("inspect_lora", { repo: "o/Many", subfolder: "b" })).result).toMatchObject({ subfolder: "b", runs: "yes" })

  seen = []
  const huge = (await run("inspect_lora", { repo: "o/Huge" })).result
  expect([huge.runs, huge.reason]).toEqual(["check", "its tensor list is above 8 MB and was not read"])
  expect(seen.filter((r) => r.url.endsWith(".safetensors"))).toHaveLength(1)

  serve((r) => { if (r.url.startsWith(HUB)) throw new TypeError("Failed to fetch"); return json({ base_repo: "b/b", adapters: [] }) })
  expect((await run("inspect_lora", { repo: "o/Sub" })).result).toEqual({ error: "Hugging Face could not be reached: Failed to fetch" })
  expect((await run("search_loras", {})).result.error).toContain("could not be reached")
})

test("a long card keeps the part about strength", () => {
  const filler = Array.from({ length: 40 }, (_, i) => `Paragraph ${i} ${"words ".repeat(40)}`).join("\n\n")
  const card = cardText(`# Title\n\n${filler}\n\n## Usage\n\nLoad it at strength 0.7.\n\n<img src="x">`)
  expect(card.length).toBeLessThanOrEqual(6000)
  expect(card).toContain("Load it at strength 0.7.")
  expect(card).toContain("…")
  expect(card).not.toContain("<img")
  expect(JSON.parse(toolContent({ card }, "inspect_lora")).card).toBe(card)
})

const ADD = { repo: "o/Good", revision: SHA, id: "new", strength: 0.8 }
test("add: the card names repo, revision, size and strength; declined sends nothing; approved follows to the alias", async () => {
  serve(engine({ "o/Good": { files: PEFT } }, undefined, { adapters: [ROW, { id: "new", aliases: ["m-new"] }] }))
  const no = await run("add_lora", ADD, () => false)
  expect(no.cards[0].what).toBe("Add adapter new from o/Good at aaaaaaaa: 2 MiB to download, default strength 0.8.")
  expect([no.result, posts()]).toEqual([{ declined: true, message: "declined by user" }, []])

  const yes = await run("add_lora", ADD)
  expect(posts().map((r) => [r.url, r.body])).toEqual([["/v1/lora/add", ADD]])
  expect(yes.result).toEqual({ ok: true, id: "new", state: "done", strength: 0.8, alias: "m-new" })
  expect(toolLine("add_lora", JSON.stringify(ADD), yes.result).text).toBe("Added adapter new, to try as m-new")

  for (const bad of [{ ...ADD, revision: "abc" }, { ...ADD, strength: 9 }, { ...ADD, id: "a.b" }, { ...ADD, file: "missing.gguf" }]) {
    const got = await run("add_lora", bad)
    expect([typeof got.result.error, got.cards]).toEqual(["string", []])
  }
})

test("add: a failed operation says why, and Stop says the engine goes on", async () => {
  serve(engine({ "o/Good": { files: PEFT } }, undefined, { operation: { id: 7, state: "failed", error: "auditing: rank too high" } }))
  const failed = (await run("add_lora", ADD)).result
  expect(failed).toEqual({ ok: false, id: "new", state: "failed", error: "auditing: rank too high" })
  expect(toolLine("add_lora", JSON.stringify(ADD), failed)).toEqual({ text: "Could not add adapter new: auditing: rank too high", tone: "failed" })

  FOLLOW.everyMs = 60_000
  serve(engine({ "o/Good": { files: PEFT } }))
  const stop = new AbortController()
  const waiting = run("add_lora", ADD, undefined, stop.signal)
  setTimeout(() => stop.abort(), 20)
  const got = (await waiting).result
  expect(got.state).toBe("running")
  expect(toolLine("add_lora", JSON.stringify(ADD), got).text).toBe("Adapter new is still being added")
})

test("remove: a 409 asks once more with the server's aliases; declined and refused stop there", async () => {
  const post = (r: Sent) => (r.body.aliases.length === 3 ? json({ operation: { id: 7, state: "running" } }, 202)
    : json({ error: { message: "aliases use polish" }, aliases: ["m-polish", "m-mix", "m-late"] }, 409))
  serve(engine({}, post, { adapters: [] }))
  const got = await run("remove_lora", { id: "polish" })
  expect(got.cards.map((c) => c.body)).toEqual([{ aliases: ["m-polish", "m-mix"] }, { aliases: ["m-polish", "m-mix", "m-late"] }])
  expect(got.cards[0].what).toContain("Deleted with it: aliases m-polish, m-mix.")
  expect(got.cards[1].what).toContain("m-late")
  expect(got.result).toEqual({ ok: true, id: "polish", state: "done", removed_aliases: ["m-polish", "m-mix", "m-late"] })

  seen = []
  serve(engine({}, post))
  expect((await run("remove_lora", { id: "polish" }, () => false)).result.declined).toBe(true)
  expect(posts()).toEqual([])

  serve(engine({}, () => json({ error: { message: "polish is pinned" } }, 409)))
  const pinned = await run("remove_lora", { id: "polish" })
  expect([pinned.cards.length, pinned.result.http, pinned.result.error.message]).toEqual([1, 409, "polish is pinned"])
})

test("set: old and new values without approval, and Undo posts the old ones", async () => {
  let n = 0
  const sse = (...d: object[]) => new Response(d.map((c) => `data: ${JSON.stringify({ choices: [c] })}\n\n`).join("") + "data: [DONE]\n\n")
  const sets = engine({}, (r) => json({ id: "polish", strength: r.body.strength, about: "old words", aliases: ["m-mix"] }))
  serve((r) => (r.url === "/v1/chat/completions" ? (n++ === 0
    ? sse({ delta: { tool_calls: [{ index: 0, id: "c", function: { name: "set_lora", arguments: '{"id":"polish","strength":0.8}' } }] }, finish_reason: "tool_calls" })
    : sse({ delta: { content: "done" }, finish_reason: "stop" })) : sets(r)))
  const chat = createChat()
  await chat.send("stronger")
  const message = chat.get().messages.find((m) => m.role === "tool")!
  expect(JSON.parse(message.content)).toEqual({ ok: true, id: "polish", old: { strength: 0.5 }, new: { strength: 0.8 }, aliases: ["m-mix"] })
  expect(chat.get().approval).toBeNull()
  await chat.undo(message)
  expect(posts().filter((r) => r.url === "/v1/lora/polish/set").map((r) => r.body)).toEqual([{ strength: 0.8 }, { strength: 0.5 }])
  expect(chat.get().messages.find((m) => m.role === "tool")!.meta!.undone).toBe("Undone. polish is as before.")
})

test("list_adapters carries strength, bits and seated", async () => {
  serve(engine({}))
  expect((await run("list_adapters", {})).result.adapters[0]).toMatchObject({ id: "polish", strength: 0.5, bits: 16, bits_choice: true, seated: true })
})

test("set bits: waits for the conversion; a failed one says why and keeps the old bits", async () => {
  serve(engine({}, undefined, { adapters: [{ ...ROW, bits: 8, strength: 0.8 }] }))
  const got = await run("set_lora", { id: "polish", bits: 8, strength: 0.8 })
  expect(posts().map((r) => r.body)).toEqual([{ strength: 0.8, bits: 8 }])
  expect(got.cards).toEqual([])
  expect(got.result).toEqual({ ok: true, id: "polish", state: "done", old: { strength: 0.5, bits: 16 }, new: { strength: 0.8, bits: 8 } })
  expect(toolLine("set_lora", '{"id":"polish","bits":8}', got.result).text).toBe("Switched adapter polish to 8-bit")

  serve(engine({}, undefined, { operation: { id: 7, state: "failed", error: "canary on c: canary failed: empty" } }))
  const failed = (await run("set_lora", { id: "polish", bits: 8 })).result
  expect(failed).toEqual({ ok: false, id: "polish", state: "failed", error: "canary on c: canary failed: empty" })
  expect(toolLine("set_lora", '{"id":"polish"}', failed)).toEqual({ text: "Could not change adapter polish: canary on c: canary failed: empty", tone: "failed" })

  seen = []
  expect((await run("set_lora", { id: "polish", bits: 4 })).result.error).toBe("bits: 16 or 8")
  expect(posts()).toEqual([])
})

test("set bits: Undo converts back and waits for it", async () => {
  let n = 0, bits = 16, id = 0, fails = false
  const sse = (...d: object[]) => new Response(d.map((c) => `data: ${JSON.stringify({ choices: [c] })}\n\n`).join("") + "data: [DONE]\n\n")
  serve((r) => {
    if (r.url === "/v1/chat/completions") return n++ % 2 === 0
      ? sse({ delta: { tool_calls: [{ index: 0, id: `c${n}`, function: { name: "set_lora", arguments: '{"id":"polish","bits":8}' } }] }, finish_reason: "tool_calls" })
      : sse({ delta: { content: "done" }, finish_reason: "stop" })
    if (r.method === "POST") { if (!fails) bits = r.body.bits; return json({ operation: { id: ++id, state: "running" } }, 202) }
    return json({ adapters: [{ ...ROW, bits }], operation: { id, state: fails ? "failed" : "done", error: "no room" } })
  })
  const chat = createChat()
  await chat.send("smaller")
  const message = () => chat.get().messages.find((m) => m.role === "tool")!
  fails = true
  await expect(chat.undo(message())).rejects.toThrow("no room")
  expect(message().meta?.undone).toBeUndefined()
  fails = false
  await chat.undo(message())
  expect(posts().filter((r) => r.url === "/v1/lora/polish/set").map((r) => r.body)).toEqual([{ bits: 8 }, { bits: 16 }, { bits: 16 }])
  expect([bits, message().meta!.undone]).toEqual([16, "Undone. polish is as before."])
})

test("add at 8 bits: the card says it and the request carries it", async () => {
  serve(engine({ "o/Good": { files: PEFT } }, undefined, { adapters: [ROW, { id: "new", bits: 8, aliases: ["m-new"] }] }))
  const got = await run("add_lora", { ...ADD, bits: 8 })
  expect(got.cards[0].what).toBe("Add adapter new from o/Good at aaaaaaaa: 2 MiB to download, default strength 0.8, stored at 8-bit.")
  expect(posts().map((r) => r.body)).toEqual([{ ...ADD, bits: 8 }])
  expect(got.result).toMatchObject({ ok: true, bits: 8, alias: "m-new" })
})

test("an adapter's status is said with what it means, and changing it asks the user first", async () => {
  serve(engine({}, () => json({ id: "polish", status: "testing" }), { adapters: [ROW] }))
  expect((await run("list_adapters", {})).result.adapters[0]).toMatchObject({ status: "live", status_means: expect.stringContaining("accepted"), about: "old words", aliases: ["m-polish", "m-mix"] })

  const no = await run("set_lora", { id: "polish", status: "testing" }, () => false)
  expect(no.cards.map((c) => c.what)).toEqual(["Mark adapter polish testing (now live)."])
  expect(no.result).toMatchObject({ declined: true })
  expect(posts()).toEqual([])

  const yes = await run("set_lora", { id: "polish", status: "testing" })
  expect(posts().map((r) => r.body)).toEqual([{ status: "testing" }])
  expect(toolLine("set_lora", '{"id":"polish"}', yes.result).text).toBe("Marked adapter polish testing")
  expect((await run("set_lora", { id: "polish", status: "planned" })).result.error).toBe("status: testing or live")

  // going live while an alias of its own is still testing is said, on the card and in the answer
  const row = { ...ROW, kind: "lora", status: "testing" }
  serve((r) => (r.url === "/v1/lora/aliases" ? json({ aliases: [{ name: "m-polish", status: "testing", adapters: ["polish"] }, { name: "m-mix", status: "testing", adapters: ["polish", "stem"] }] })
    : r.method === "POST" ? json({ id: "polish", status: "live" }) : json({ adapters: [row, { id: "stem", kind: "lora" }] })))
  const up = await run("set_lora", { id: "polish", status: "live" })
  expect(up.cards[0].what).toContain("Its own alias m-polish stays testing")
  expect(up.result.testing_aliases).toEqual(["m-polish"])
})
