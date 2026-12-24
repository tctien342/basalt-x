/**
 * The Tools page and the alias form on a made-up server: http://localhost:5180/dev/tools.html#/tools and #/models/aliases/m-trader
 * Only `index.html` is built, so this page is never shipped. `theme=light`; `slow=2000`: every answer takes so many ms; `broken`: a try fails.
 * The assistant runs too, with a script instead of a model: what it is asked is answered with the next of the calls in `SAYS`.
 */
import { StrictMode } from "react"
import { createRoot } from "react-dom/client"

import { world } from "./engine"
import { toolsServer } from "./tools-server"
import "../src/index.css"

const query = new URLSearchParams(location.search), theme = query.get("theme") ?? "dark", slow = Number(query.get("slow") ?? 0)
document.documentElement.dataset.theme = theme
localStorage.setItem("basalt.theme", theme)

const server = toolsServer(undefined, query.has("broken") ? () => ({ ok: false, result: null, stdout: "asked for 7 days\n", error: "RuntimeError: curl: (6) Could not resolve host: prices.example", line: 7, ms: 1204 }) : undefined)
const alias = (name: string, over: object = {}) => ({ name, adapters: [], weights: {}, display: "", purpose: "", about: "", instructions: "", skills: [], status: "live", looped: false, routing_mode: "explicit", served: true, protected: null, tools: server.aliases[name], ...over })
const ALIASES = [alias("m-base", { protected: "the model's base alias" }), alias("m-trader", { display: "Trader", purpose: "Questions about shares" }), alias("m-writer", { notes: false })]
const SAYS: [string, object][] = [["tool_read", {}], ["tool_write", { old: "timeout=10", new: "timeout=20", description: "The closing prices of a share, newest first. Use it when the user asks what a share cost." }], ["tool_try", { args: { symbol: "NVDA", days: 7 } }], ["tool_save", {}]]
let turn = 0

const json = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } })
window.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
  const { pathname: path, search } = new URL(input instanceof Request ? input.url : String(input), location.href), method = init?.method ?? "GET", body = typeof init?.body === "string" ? JSON.parse(init.body) : {}
  const stream = (lines: unknown[]) => new Response(lines.map((l) => `data: ${JSON.stringify(l)}\n\n`).join(""), { headers: { "Content-Type": "text/event-stream" } })
  if (path === "/api/state/stream") return stream([world("idle", "run", 0).frame])
  if (slow) await new Promise((r) => setTimeout(r, slow))
  if (path.startsWith("/v1/tools")) { const got = server.answer(method, path + search, body); return json(got.body, got.status) }
  if (path === "/v1/lora/aliases/validate") return json({ errors: [], warnings: [] })
  if (path === "/v1/lora/aliases") return json({ base: "m-base", r_cap: 64, arena: [], aliases: ALIASES })
  if (path === "/v1/lora") return json({ adapters: [], operation: null, engine_up: true, checked_at: null })
  if (path === "/v1/skills") return json({ skills: [] })
  if (path.endsWith("/prompt")) return json({ blocks: [{ name: "rules", text: "Tools whose names start with internal_ are run by the engine.", tokens: 1840 }, { name: "tool", text: "internal_mini_batch", tokens: 960 }] })
  if (path.startsWith("/v1/lora/aliases/") && method === "POST") { const row = ALIASES.find((a) => a.name === decodeURIComponent(path.split("/").pop()!))!; Object.assign(row, body); server.aliases[row.name] = body.tools ?? {}; return json({ alias: row }) }
  if (path === "/v1/models") return json({ data: [{ id: "m-base" }] })
  if (path === "/v1/chat/completions") {
    const next = SAYS[turn++]
    return stream([next ? { choices: [{ delta: { tool_calls: [{ index: 0, id: `c${turn}`, function: { name: next[0], arguments: JSON.stringify(next[1]) } }] }, finish_reason: "tool_calls" }] } : { choices: [{ delta: { content: "The tool now waits longer for the server, and it is saved." }, finish_reason: "stop" }] }])
  }
  return json({}, path.startsWith("/v1/") || path.startsWith("/api/") ? 404 : 200)
}) as typeof fetch

const { default: App } = await import("../src/App")
createRoot(document.getElementById("root")!).render(<StrictMode><App /></StrictMode>)
