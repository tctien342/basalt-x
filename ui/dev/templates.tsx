/**
 * The Template studio and the choice in the alias form, on a made-up server: http://localhost:5180/dev/templates.html#/templates, #/templates/short-effort (in use), #/templates/no-line-end (stopped), #/models/aliases/m-coder
 * Only `index.html` is built, so this page is never shipped. `theme=light`; `empty`: none of one's own; `old`: a server without the routes; `moved`: every save meets a newer version; `fail`: replies end with an error.
 */
import { StrictMode } from "react"
import { createRoot } from "react-dom/client"

import { world } from "./engine"
import { replyTo, SOURCE, templatesServer } from "./templates-server"
import "../src/index.css"

const query = new URLSearchParams(location.search), theme = query.get("theme") ?? "dark"
document.documentElement.dataset.theme = theme
localStorage.setItem("basalt.theme", theme)
const alias = (name: string, defaults: Record<string, unknown> = {}, over: object = {}) => ({ name, adapters: [], weights: {}, display: "", purpose: "", about: "", instructions: "", skills: [], status: "live", looped: false, routing_mode: "explicit", served: true, protected: null, defaults, ...over })
const ALIASES = [alias("m-base", {}, { protected: "the model's base alias" }), alias("m-coder", { chat_template: "short-effort", temperature: 0.6 }), alias("m-agent"), alias("m-writer")]
const server = templatesServer(() => ALIASES)
if (query.has("empty")) { server.all.clear(); ALIASES[1].defaults = {} }
const json = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } })
const flow = (lines: unknown[], pause: number, stay: boolean, signal?: AbortSignal | null) => new Response(new ReadableStream({
  async start(c) {
    let over = false
    signal?.addEventListener("abort", () => { over = true; try { c.error(new DOMException("stopped", "AbortError")) } catch { /* it was at its end */ } })
    for (const l of lines) { if (over) return; c.enqueue(new TextEncoder().encode(`data: ${JSON.stringify(l)}\n\n`)); if (pause) await new Promise((r) => setTimeout(r, pause)) }
    if (!stay && !over) c.close()
  },
}), { headers: { "Content-Type": "text/event-stream" } })
window.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
  const { pathname: path } = new URL(input instanceof Request ? input.url : String(input), location.href), method = init?.method ?? "GET", body = typeof init?.body === "string" ? JSON.parse(init.body) : {}
  if (path === "/api/state/stream") return flow([world("idle", "run", 0).frame], 0, true)
  if (path.startsWith("/v1/chat-templates")) {
    if (query.has("old")) return json({ error: { message: "not found" } }, 404)
    await new Promise((r) => setTimeout(r, 80))
    const id = path.split("/")[3], row = id && server.all.has(id) ? server.row(id) : null
    if (method === "PUT" && row && query.has("moved")) server.save(id, { ...row, source: SOURCE.replace("Think carefully", "Think slowly"), note: "From elsewhere" })
    const got = server.answer(method, path, body)
    return json(got.body, got.status)
  }
  if (path === "/v1/lora/aliases/validate") return json({ errors: [], warnings: [] })
  if (path === "/v1/lora/aliases") return json({ base: "m-base", r_cap: 64, arena: [], aliases: ALIASES, loop_guard: "full" })
  if (path.startsWith("/v1/lora/aliases/") && method === "POST") { const a = ALIASES.find((x) => x.name === decodeURIComponent(path.split("/").pop()!))!; Object.assign(a, body); return json({ alias: a }) }
  if (path === "/v1/lora") return json({ adapters: [], operation: null, engine_up: true, checked_at: null })
  if (path === "/v1/skills") return json({ skills: [] })
  if (path === "/v1/chats") return json({ available: true, chats: [{ id: "c1", title: "A made-up chat", rev: 1 }] })
  if (path === "/v1/chats/c1") return json({ id: "c1", rev: 1, messages: [{ role: "user", content: "How far is the moon?" }, { role: "assistant", content: "About 384,000 km.", reasoning: "The mean distance." }] })
  if (path === "/v1/models") return json({ data: ALIASES.map((a) => ({ id: a.name, reasoning: { supported_efforts: ["xhigh", "medium", "low", "none"], default_effort: "xhigh" } })) })
  if (path === "/v1/chat/completions") return query.has("fail") ? json({ error: { message: "The engine is asleep and could not be woken." } }, 503) : flow(replyTo(body), 30, false, init?.signal)
  return json({}, path.startsWith("/v1/") || path.startsWith("/api/") ? 404 : 200)
}) as typeof fetch

const { default: App } = await import("../src/App")
createRoot(document.getElementById("root")!).render(<StrictMode><App /></StrictMode>)
