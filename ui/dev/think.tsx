/**
 * The Thinking studio, the alias form and a request led by a template, on a made-up server: http://localhost:5180/dev/think.html#/thinking, #/models/aliases/m-coder (one template), m-all (several) m-modes (thinking modes with auto) and #/requests
 * Only `index.html` is built, so this page is never shipped. `theme=light`; `speed=20`: so many times faster; `empty`: no templates; `old`: a server without them; `broken`: a file that cannot be read; `fail`: replies end with an error.
 */
import { StrictMode } from "react"
import { createRoot } from "react-dom/client"

import { world } from "./engine"
import { closenessServer } from "./closeness-server"
import { reply, thinkServer } from "./think-server"
import "../src/index.css"

const query = new URLSearchParams(location.search), theme = query.get("theme") ?? "dark", speed = Number(query.get("speed") ?? 1)
document.documentElement.dataset.theme = theme
localStorage.setItem("basalt.theme", theme)
const server = thinkServer(query.has("empty") ? [] : undefined)
const alias = (name: string, defaults: Record<string, unknown> = {}, over: object = {}) => ({ name, adapters: [], weights: {}, display: "", purpose: "", about: "", instructions: "", skills: [], status: "live", looped: false, routing_mode: "explicit", served: true, protected: null, defaults, ...over })
const ALIASES = [alias("m-base", {}, { protected: "the model's base alias" }), alias("m-coder", { thinking_template: "fix-bug", temperature: 0.6 }), alias("m-agent", { thinking_template: "agent-step" }), alias("m-reviewer", { thinking_template: "agent-step" }), alias("m-writer"), alias("m-fast", { missed_q2: "all", prompt_mode: "performance", adaptive_k: 12 }), alias("m-modes", { thinking_modes: ["off", "low", "medium", "xhigh"], reasoning_effort: "auto", auto_thinking: { by: "model", start: "medium" } }), alias("m-all", { thinking_template: ["fix-bug", "agent-step", "chat"] })]
for (const a of ALIASES) server.use(a.name, a.defaults.thinking_template)
const closeness = closenessServer()
const json = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } })
/** What the log keeps of a reply: r1 led by its alias's template, r2 by one that was picked, r3 by none. */
const logged = (id = "r1"): object => {
  const t = server.rows[0] ?? thinkServer().rows[0], all = reply(t) as any[], part = (k: string) => all.map((c) => c.choices[0]?.delta[k] ?? "").join("")
  const picked = id === "r1" ? undefined : server.pick(id === "r2" ? "a bug" : "", ["fix-bug", "agent-step", "chat"]), led = all.at(-2).thinking_template
  const ran: Record<string, object> = { r4: { mode: "xhigh", asked: null, auto: "decision", why: null, p: 0.82, probabilities: { off: 0.02, low: 0.04, medium: 0.12, xhigh: 0.82 }, ms: 610, model: "m-base" },
    r5: { mode: "xhigh", asked: null, auto: "model", why: null, steps: [{ mode: "medium", at: 0 }, { mode: "xhigh", at: 148 }] }, r6: { mode: "low", asked: "max", auto: null, why: "not_a_mode" } }
  if (ran[id]) return { ...logged(), id, model: "m-modes", thinking_template: undefined, engine: { finish: "stop", slot: 1, reasoning_effort: (ran[id] as { mode: string }).mode, thinking_mode: ran[id] } }
  return { id, path: "/v1/chat/completions", model: "m-coder", state: "completed", asked: "This Python function should give the last n lines", started_at: Date.now() / 1000 - 300, wallclock_s: 14.2, first_token_s: 0.4, wrote_s: 11.8, http_status: 200, stream: true, tools: [],
    input: JSON.stringify({ messages: [{ role: "user", content: "This Python function should give the last n lines of a file. Find the bug." }] }), output: part("content"), reasoning: part("reasoning_content"), usage: all.at(-1).usage, thinking_template: picked ? { ...led, picked, ...(picked.name ? {} : { name: null, phases: [], inserts: 0, defers: 0 }) } : led }
}
window.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
  const { pathname: path } = new URL(input instanceof Request ? input.url : String(input), location.href), method = init?.method ?? "GET", body = typeof init?.body === "string" ? JSON.parse(init.body) : {}
  const flow = (lines: unknown[], pause: number, stay = false) => new Response(new ReadableStream({
    async start(c) {
      let over = false
      init?.signal?.addEventListener("abort", () => { over = true; try { c.error(new DOMException("stopped", "AbortError")) } catch { /* it was at its end */ } })
      for (const [i, l] of lines.entries()) { if (over) return; c.enqueue(new TextEncoder().encode(`data: ${JSON.stringify(l)}\n\n`)); if (pause && i % Math.max(1, speed) === 0) await new Promise((r) => setTimeout(r, pause)) }
      if (!stay && !over) c.close()
    },
  }), { headers: { "Content-Type": "text/event-stream" } })
  if (path === "/api/state/stream") return flow([world("idle", "run", 0).frame], 0, true)
  if (path.startsWith("/v1/thinking")) {
    if (query.has("old")) return json({ error: { message: "not found" } }, 404)
    const got = server.answer(method, path, body)
    if (query.has("broken") && method === "GET") Object.assign(got.body as object, { broken: [{ file: "review.json", why: "the shares sum to 0.9, not to 1" }] })
    return json(got.body, got.status)
  }
  if (path === "/v1/lora/aliases/validate") return json({ errors: [], warnings: [] })
  if (path === "/v1/lora/aliases") return json({ base: "m-base", r_cap: 64, arena: [], aliases: ALIASES, modes: true, missed_q2: true, layer_runs: 3, thinking_switch: true, loop_guard: "full", expert_modes: [{ id: "auto-128-512", name: "Moving", about: "Follows the reply.", source: "", kept: 128, of: 512, fewest: 128, most: 512 }] })
  if (path === "/v1/lora") return json({ adapters: [], operation: null, engine_up: true, checked_at: null })
  if (path.startsWith("/v1/alias-check")) return json(closeness.answer(method, path, body))
  if (path === "/v1/skills") return json({ skills: [] })
  if (path.startsWith("/v1/lora/aliases/") && method === "POST") { const a = ALIASES.find((x) => x.name === decodeURIComponent(path.split("/").pop()!))!; Object.assign(a, body); server.use(a.name, a.defaults.thinking_template); return json({ alias: a }) }
  if (path === "/v1/models") return json({ data: ["m-base", "m-coder", "m-agent", "m-writer", "m-modes"].map((id) => ({ id, reasoning: { levels: ["off", "low", "medium", "xhigh", "max"],
    ...(id === "m-modes" ? { supported_efforts: ["auto", "xhigh", "medium", "low", "none"], default_effort: "auto", own_modes: true } : { supported_efforts: ["xhigh", "medium", "low", "none"], default_effort: "xhigh" }) } })) })
  if (path === "/api/monitor") return json(new URLSearchParams(new URL(String(input), location.href).search).has("id") ? logged(new URLSearchParams(new URL(String(input), location.href).search).get("id")!) : { requests: ["r1", "r2", "r3", "r4", "r5", "r6"].map(logged), in_flight: 0, capacity: 100 })
  if (path === "/v1/chat/completions") {
    const wide = 0.75 + Math.random() * 0.5
    await new Promise((r) => setTimeout(r, 400 / speed))
    return query.has("fail") ? json({ error: { message: "The engine is asleep and could not be woken." } }, 503) : flow(reply(body.thinking_template === "free" ? null : body.thinking_template, wide), 16)
  }
  return json({}, path.startsWith("/v1/") || path.startsWith("/api/") ? 404 : 200)
}) as typeof fetch

const { default: App } = await import("../src/App")
createRoot(document.getElementById("root")!).render(<StrictMode><App /></StrictMode>)
