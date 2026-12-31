/**
 * The Comparison page on a made-up server that streams: http://localhost:5180/dev/compare.html#/compare
 * Only `index.html` is built, so this page is never shipped. `theme=light`; `n=4`: so many aliases are chosen; `kind=text|html|svg`; `speed=3`: so many times faster; `go`: it runs at once; `fail`: the second alias
 * ends with an error; `endless`: the second page has a script that never ends; `places=2`: the engine has so many places, the others wait.
 */
import { StrictMode } from "react"
import { createRoot } from "react-dom/client"

import { made } from "./compare-outputs"
import { world } from "./engine"
import "../src/index.css"

const query = new URLSearchParams(location.search), theme = query.get("theme") ?? "dark", speed = Number(query.get("speed") ?? 1), places = Number(query.get("places") ?? 5)
document.documentElement.dataset.theme = theme
localStorage.setItem("basalt.theme", theme)
const NAMES = [["flash-base", "The model as it is."], ["flash-coder", "For work on code: short answers, low temperature."], ["flash-writer", "Vietnamese prose with an adapter of its own."], ["flash-uncen", "Answers without refusing."], ["flash-agent", "For agents with many tools."], ["flash-teacher", "Explains step by step."]]
const kind = query.get("kind"), n = Number(query.get("n") ?? 0)
if (n || kind) localStorage.setItem("basalt.compare", JSON.stringify({ kind: kind ?? "text", times: Number(query.get("times")) || 1, picks: Array.from({ length: n || 2 }, (_, i) => ({ model: NAMES[i % NAMES.length][0], effort: i === 2 ? "none" : "" })) }))
const json = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } })
const rest = (ms: number) => new Promise((r) => setTimeout(r, ms / speed))
let working = 0
const chunk = (delta: object, more: object = {}) => ({ choices: [{ index: 0, delta, finish_reason: null }], ...more })

/** One reply, as the server sends it: progress of the prompt, thinking, text, the figures. */
async function* reply(hand: number, asked: string): AsyncGenerator<unknown> {
  const what = /SVG/.test(asked) ? "svg" : /HTML/.test(asked) ? "html" : "text", { thinking, text } = made(what, hand), pace = [58.4, 71.2, 83.6, 49.7, 66.1, 77.8][hand], began = Date.now()
  yield chunk({ role: "assistant", content: "" })
  while (working >= places) await rest(100)
  working++
  try {
    for (let i = 1; i <= 4; i++) { await rest(130 + hand * 20); yield chunk({ role: "assistant", content: null }, { prompt_progress: { total: 2400, processed: i * 600 } }) }
    // some four characters a token; several tokens go into one step, as timers are not finer
    const step = what === "text" ? 8 : 22
    for (let i = 0; i < thinking.length; i += step) { yield chunk({ reasoning_content: thinking.slice(i, i + step) }); await rest((step / 4 / pace) * 1000) }
    if (query.has("fail") && hand === 1) { yield { error: { message: "The engine ran out of room for this conversation." } }; return }
    const said = query.has("endless") && hand === 1 ? text.replace("<script>", "<script>while (true) {}\n") : text
    for (let i = 0; i < said.length; i += step) { yield chunk({ content: said.slice(i, i + step) }); await rest((step / 4 / pace) * 1000 * (what === "html" ? 0.35 : 1)) }
    yield { choices: [{ index: 0, delta: {}, finish_reason: "stop" }] }
    const think = Math.round(thinking.length / 4), tokens = think + Math.round(text.length / 3.6)
    yield { choices: [], usage: { completion_tokens: tokens, completion_tokens_details: { reasoning_tokens: think } }, timings: { predicted_per_second: pace, predicted_ms: Date.now() - began } }
  } finally { working-- }
}
const flow = (lines: AsyncIterable<unknown> | Iterable<unknown>, stay = false, signal?: AbortSignal | null) => new Response(new ReadableStream({
  async start(c) {
    let over = false
    signal?.addEventListener("abort", () => { over = true; try { c.error(new DOMException("stopped", "AbortError")) } catch { /* it was at its end */ } })
    for await (const l of lines) { if (over) return; c.enqueue(new TextEncoder().encode(`data: ${JSON.stringify(l)}\n\n`)) }
    if (!stay && !over) c.close()
  },
}), { headers: { "Content-Type": "text/event-stream" } })
let asks = 0
const real = window.fetch.bind(window)
window.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
  const { pathname: path } = new URL(input instanceof Request ? input.url : String(input), location.href), body = typeof init?.body === "string" ? JSON.parse(init.body) : {}
  if (path.startsWith("/fonts/")) return real(input, init)
  if (path === "/api/state/stream") return flow([world("idle", "run", 0).frame], true)
  if (path === "/v1/models") return json({ data: NAMES.map(([id], i) => ({ id, adapters: i ? [] : undefined, reasoning: { supported_efforts: ["xhigh", "medium", "low", "none"], default_effort: i === 2 ? "none" : "xhigh" } })) })
  if (path === "/v1/lora/aliases") return json({ base: "flash-base", r_cap: 64, arena: [], aliases: NAMES.map(([name, about]) => ({ name, about })) })
  if (path === "/v1/chat/completions") { await rest(120); const at = NAMES.findIndex(([id]) => id === body.model); return flow(reply(at < 0 ? asks++ % 6 : at, body.messages.at(-1).content), false, init?.signal) }
  return json({}, path.startsWith("/v1/") || path.startsWith("/api/") ? 404 : 200)
}) as typeof fetch

const { default: App } = await import("../src/App")
createRoot(document.getElementById("root")!).render(<StrictMode><App /></StrictMode>)
if (query.has("go")) {
  const { compare } = await import("../src/features/compare/store"), { EXAMPLES } = await import("../src/features/compare/domain")
  await compare.open()
  compare.write(query.has("long") ? Array(9).fill(EXAMPLES[compare.get().kind][0].prompt).join(" ") : EXAMPLES[compare.get().kind][0].prompt)
  if (query.has("hide")) { const h = compare.run("flash-next"); if (h) compare.hide(compare.get().shown, true) } else compare.run("flash-next")
}
