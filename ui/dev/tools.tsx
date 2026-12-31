/**
 * The Tools page and the alias form on a made-up server: http://localhost:5180/dev/tools.html#/tools and #/models/aliases/m-trader
 * Only `index.html` is built, so this page is never shipped. `theme=light`; `slow=2000`: every answer takes so many ms; `broken`: a try fails until the
 * assistant has repaired the tool; `try=8000`: a try takes so long; `away`: the engine has no model; `nosystem`: no System tools; `noq2`: an engine without 2-bit copies.
 * `skills=150`: so many made-up skills, at #/skills.
 * In the chat, a question that begins with "Compare" adds one comparison, with "Add these" ten, and "How did" reads them (comparisons-server.ts).
 * The assistant runs too, with a script instead of a model (`SAYS`), written out bit by bit as a model would.
 */
import { StrictMode } from "react"
import { createRoot } from "react-dom/client"

import { comparisonsServer } from "./comparisons-server"
import { world } from "./engine"
import { toolsServer } from "./tools-server"
import "../src/index.css"

const query = new URLSearchParams(location.search), theme = query.get("theme") ?? "dark", slow = Number(query.get("slow") ?? 0)
document.documentElement.dataset.theme = theme
localStorage.setItem("basalt.theme", theme)

const KEPT = { state: { set: { "NVDA 7": [{ day: "2026-12-23", close: 188.4 }], asked: { NVDA: 42, AMD: 7 } }, gone: ["NVDA 30"] }, shared: { set: { exchange_open: false }, gone: [] } }
const server = toolsServer(undefined, (body) => (/state\[project\]/.test(String(body.code)) ? { ok: true, result: { new: "bun-v1.4.2", before: null, date: "2026-12-18", changes: "- Faster start\n- Two fixes" }, stdout: "", error: null, line: null, ms: 640, state: { set: { "oven-sh/bun": "bun-v1.4.2" }, gone: [] }, shared: null } : /releases/.test(String(body.code)) ? RELEASE(String(body.code)) : query.has("broken") && !String(body.code).includes("timeout=20") ? { ok: false, result: null, stdout: "asked for 7 days\n", error: "RuntimeError: curl: (6) Could not resolve host: prices.example", line: 7, ms: 1204 } : { ok: true, result: [{ day: "2026-12-23", close: 188.4 }], stdout: "asked for 7 days\n", error: null, line: null, ms: 388, ...KEPT }))
const alias = (name: string, over: object = {}) => ({ name, adapters: [], weights: {}, display: "", purpose: "", about: "", instructions: "", skills: [], status: "live", looped: false, routing_mode: "explicit", served: true, protected: null, avatar: "", tools: server.aliases[name], ...over })
const MODES = [["auto-128-512", "Auto, as few as it can", "Reads the prompt with all experts, starts the answer with the 256 of each layer that it calls for, and then follows the answer: more when it asks for others, fewer when it does not need them.", 256], ["auto-256", "Auto, 256 a layer", "Reads the prompt with all experts, then answers with the 256 of 512 in each layer that this prompt calls for.", 256], ["code", "Coding", "For code and agents. Knows less of everything else.", 256], ["daily", "General English", "For everyday English.", 320]]
  .map(([id, name, about, n]) => ({ id, name, about, source: "made up", kept: 48 * (n as number), of: 48 * 512, fewest: n, most: n }))
const ALIASES = [alias("m-base", { protected: "the model's base alias" }), alias("m-trader", { display: "Trader", purpose: "Questions about shares" }), alias("m-writer", { notes: false })]
const WORK = ["Review", "Test", "Draw", "Translate", "Deploy", "Measure", "Document", "Tiếng Việt cho"], THINGS = ["a pull request", "charts", "a database", "React pages", "letters", "an API", "spreadsheets", "photos", "a shell script", "slides"], REPOS = ["acme/agent-skills", "northwind/toolbox", "umbra/skills", "vercel-like/web-skills"]
const SKILLS = Array.from({ length: Number(query.get("skills") ?? 0) }, (_, i) => {
  const name = `${WORK[i % WORK.length]} ${THINGS[i % THINGS.length]}${i >= 40 ? ` ${Math.floor(i / 40) + 1}` : ""}`, own = i % 11 === 3, size = 900 + (i * 733) % 9000
  return { id: `skill-${i}`, name, description: `How to ${name.toLowerCase()}: what to look at first, what to leave alone, and how to say what was found.`, source: own ? { own: true } : { url: `https://github.com/${REPOS[i % 4]}`, commit: "0123456789" }, pack: own ? undefined : REPOS[i % 4], run: own ? "sandbox" : undefined,
    files: [{ path: "SKILL.md", size }, { path: "scripts/run.py", size: size / 2 }], bytes: size * 1.5, skill_md_bytes: size, tokens: Math.round(size / 4), users: i % 13 === 0 ? ["m-trader"] : i % 17 === 0 ? ["m-writer", "m-trader"] : [], update: { available: i % 29 === 5 } }
})
const ADAPTERS = ["attention, GDN", "output head"].flatMap((targets, i) => Array.from({ length: 6 }, (_, j) => ({ id: `style-${i}${j}`, status: j % 3 ? "live" : "testing", kind: "lora", about: "Writes in the voice of old letters, short and warm.", source: {}, targets, engine_bytes: 5e7, revision: "a1", rank: 16, strength: 1 })))
const CODE = (at: string) => `import requests


def run(project: str):
    answer = requests.get(f"https://api.github.com/repos/{project}/releases/${at}", timeout=20)
    answer.raise_for_status()
    newest = answer.json()
    return {
        "version": newest["tag_name"],
        "date": newest["published_at"][:10],
        "changes": newest["body"],
    }
`
const RELEASE = (code: string) => (code.includes("releases/latest") ? { ok: true, result: { version: "v1.30.0", date: "2026-12-18", changes: "- Faster start\n- Two fixes" }, stdout: "", error: null, line: null, ms: 640 }
  : { ok: false, result: null, stdout: "", error: "HTTPError: 404 Client Error: Not Found for url: https://api.github.com/repos/ziglang/zig/releases/newest", line: 6, ms: 512 })
type Say = [string, object] | string
/** By what the user asked: a new tool, a repair, anything else. */
const SAYS: Record<"write" | "repair" | "other", Say[]> = {
  write: [["tool_read", {}], ["tool_write", { name: "github_release", label: "Newest release", description: "Gives the newest release of a GitHub project: its version, date and what changed. Use it when the user asks what is new in a project.", kind: "system",
    params: [{ name: "project", type: "string", about: "owner and name, such as ziglang/zig" }], code: CODE(query.has("broken") ? "newest" : "latest") }], "The tool asks GitHub for the newest release of a project. Try it with a project of yours, such as `ziglang/zig`."],
  repair: [["tool_read", {}], ["tool_write", { old: "/releases/newest", new: "/releases/latest" }], "GitHub has no address `newest`: it is called `latest`. I corrected that; try it again."],
  other: [["tool_read", {}], ["tool_write", { old: "timeout=10", new: "timeout=20", description: "The closing prices of a share, newest first. Use it when the user asks what a share cost." }], ["tool_try", { args: { symbol: "NVDA", days: 7 } }], ["tool_save", {}], "The tool now waits longer for the server, and it is saved."],
}

const PEERS = [{ name: "m-base" }, { name: "Trader" }, { name: "m-writer" }], LOAD: Say = ["load_skill", { names: ["comparisons"] }]
const comparisons = comparisonsServer((model, repeat, kind) => (kind === "html" && model !== "m-base" ? { try: 2, ...(model === "m-writer" ? { state: "failed", why: "faulty", check: { sound: false, browser: true, errors: [], notes: [] }, error: "Still faulty after 2 retries: Uncaught TypeError: ring is null" } : {}) } : model === "m-writer" && repeat === 2 ? { state: "failed", finish: null, figures: {}, error: "The alias m-writer is gone." } : { text: `The sky scatters blue light more than red, says ${model}.` }))
setInterval(() => comparisons.step(), 1500)
/** The agent's calls for a question about comparisons; the lines of "Add these" are a test each. */
const compares = (asked: string): Say[] | null =>
  asked.startsWith("Compare") ? [LOAD, ["add_comparisons", { tests: [{ title: "Why the sky is blue", from: "message", starts: asked.split("\n").slice(1).join(" ").slice(0, 30) }], aliases: PEERS, repeats: 2 }], "Added. Each of the three aliases answers your text twice; you see how far they are under the call."]
  : asked.startsWith("Add these") ? [LOAD, ["add_comparisons", { tests: asked.split("\n").slice(1).map((l) => ({ title: l.replace(/^\d+\. /, "").split(" ").slice(0, 4).join(" "), from: "message", starts: l, ends: l })), aliases: PEERS, kind: "html" }], "All ten are in the queue and run one after another. Good night."]
  : asked.startsWith("Let comparisons") ? [LOAD, ["set_comparisons_beside_requests", { limit: "percent", value: 10 }], "Done: beside other requests they take at most 10 % of the engine's time."]
  : asked.startsWith("How did") ? [["list_comparisons", {}], ["read_comparison", { id: comparisons.all[0]?.id }], "The first one is done. **m-base** is the clearest: it names the cause at once. One answer of m-writer failed, as the alias is gone."] : null
const json = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } })
window.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
  const { pathname: path, search } = new URL(input instanceof Request ? input.url : String(input), location.href), method = init?.method ?? "GET", body = typeof init?.body === "string" ? JSON.parse(init.body) : {}
  /** Stays open, and comes in pieces when there is a pause between them. */
  const flow = (lines: unknown[], pause: number, stay = false) => new Response(new ReadableStream({
    async start(c) {
      let over = false
      init?.signal?.addEventListener("abort", () => { over = true; try { c.error(new DOMException("stopped", "AbortError")) } catch { /* it was at its end */ } })
      for (const l of lines) { if (over) return; c.enqueue(new TextEncoder().encode(`data: ${JSON.stringify(l)}\n\n`)); if (pause) await new Promise((r) => setTimeout(r, pause)) }
      if (!stay && !over) c.close()
    },
  }), { headers: { "Content-Type": "text/event-stream" } })
  if (path === "/api/state/stream") { const { frame } = world("idle", "run", 0); return flow([query.has("away") ? { ...frame, live: { ...frame.live, state: "unloaded" } } : frame], 0, true) }
  if (slow) await new Promise((r) => setTimeout(r, slow))
  if (path === "/v1/tools/try" && query.has("try")) await new Promise((r, no) => { setTimeout(r, Number(query.get("try"))); init?.signal?.addEventListener("abort", () => no(new DOMException("stopped", "AbortError"))) })
  const compared = comparisons.ask(method, path + search, body)
  if (compared) return json(compared.data, compared.status)
  if (path.startsWith("/v1/tools")) {
    const got = server.answer(method, path + search, body)
    if (query.has("nosystem") && path === "/v1/tools") Object.assign(got.body as object, { system: { ready: false, why: "the user basalt-tools is missing: run serve/tools_user.sh on the machine", user: "basalt-tools" } })
    return json(got.body, got.status)
  }
  if (path === "/v1/lora/aliases/validate") return json({ errors: [], warnings: [] })
  if (path === "/v1/lora/aliases") return json({ base: "m-base", r_cap: 64, arena: [], aliases: ALIASES, modes: true, missed_q2: !query.has("noq2"), expert_modes: MODES })
  if (path === "/v1/lora") return json({ adapters: ADAPTERS, operation: null, engine_up: true, checked_at: null })
  if (path === "/v1/skills") return json({ skills: SKILLS })
  if (path.endsWith("/prompt")) return json({ blocks: [{ name: "rules", text: "Tools whose names start with internal_ are run by the engine.", tokens: 1840 }, { name: "tool", text: "internal_mini_batch", tokens: 960 }] })
  if (path.startsWith("/v1/lora/aliases/") && method === "POST") { const row = ALIASES.find((a) => a.name === decodeURIComponent(path.split("/").pop()!))!; Object.assign(row, body); server.aliases[row.name] = body.tools ?? {}; return json({ alias: row }) }
  if (path === "/v1/models") return json({ data: ALIASES.map((a) => ({ id: a.name, ...(a.protected ? {} : { adapters: a.adapters }) })) })
  if (path === "/v1/chat/completions") {
    const messages = body.messages as { role: string; content: string }[], at = messages.findLastIndex((m) => m.role === "user"), content = messages[at].content as string | { type: string; text?: string }[], asked = typeof content === "string" ? content : content.at(-1)?.text ?? ""
    const nth = messages.slice(at).filter((m) => m.role === "assistant").length, says = compares(asked) ?? SAYS[asked.startsWith("Write this tool") ? "write" : asked.startsWith("The last try failed") ? "repair" : "other"], next = says[Math.min(nth, says.length - 1)]
    const bits = (text: string) => text.match(/[\s\S]{1,6}/g) ?? []
    if (typeof next === "string") return flow([...bits(next).map((content) => ({ choices: [{ delta: { content } }] })), { choices: [{ delta: {}, finish_reason: "stop" }] }], 15)
    return flow([...Array.from({ length: 12 }, () => ({ choices: [{ delta: { reasoning_content: "Which address answers this? " } }] })), { choices: [{ delta: { tool_calls: [{ index: 0, id: `c${at} ${nth}`, function: { name: next[0], arguments: "" } }] } }] },
      ...bits(JSON.stringify(next[1])).map((text) => ({ choices: [{ delta: { tool_calls: [{ index: 0, function: { arguments: text } }] } }] })), { choices: [{ delta: {}, finish_reason: "tool_calls" }] }], 30)
  }
  return json({}, path.startsWith("/v1/") || path.startsWith("/api/") ? 404 : 200)
}) as typeof fetch

const { default: App } = await import("../src/App")
createRoot(document.getElementById("root")!).render(<StrictMode><App /></StrictMode>)
