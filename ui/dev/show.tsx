/**
 * The Overview on a made-up engine, to work on the training show: http://localhost:5180/dev/show.html?play=lora&at=run
 * Only `index.html` is built, so this page is never shipped. `play`, `at`: see engine.ts. `theme=light`, `speed=4`, `bare` (no bar).
 * `copies=busy|still|unused|grow|shrink|empty|off`: what the 2-bit copies do (busy in a chat, else still); `cold`: their size is fixed at the start, as on an older engine.
 * `index=5|45|98|waits|cards|end`: search vectors are made, so many percent done, and `reading=0..4` sources are read (knowledge.ts); also at #/knowledge and #/knowledge/nextjs. `flip=6`: a chat comes and goes every 6 s.
 * `profile=ready|empty|waiting|running|refused|broken|cannot|old`: the Profile view at #/engine/profile (profile.ts); Measure works there, also with a test prompt.
 * `caches=up|unloaded|refused|old`: the Cache view at #/engine/cache (caches.ts); a reset empties its row for a while.
 * `bench=1..8|old|at4|busy|mixed`: past runs at #/engine/benchmark (benchmarks.ts).
 * `mark=idle|read|write|load|off`: what the engine does, for the mark in the menu; it may be changed in the address while the page runs.
 * `heat=cool|warm|ram|cpu|card|ssd|cap|all`: what is throttled. `guard=ready|start|hold|full`: the device guard.
 * The settings are at #/engine/settings?open=speed; a new size for the copies is carried out.
 * The bar tells what a frame costs: open it full screen on an ordinary laptop after a change to the picture.
 */
import { StrictMode } from "react"
import { createRoot } from "react-dom/client"

import { runs } from "./benchmarks"
import { cacheStore } from "./caches"
import { copyStore, guarded, heated, world, type At, type Copies, type Play } from "./engine"
import { knowledge } from "./knowledge"
import { profiler, type Show } from "./profile"
import "../src/index.css"

const query = new URLSearchParams(location.search), play = (query.get("play") ?? "lora") as Play, at = (query.get("at") ?? "run") as At
const speed = Number(query.get("speed") ?? 1), opened = performance.now(), seconds = () => ((performance.now() - opened) / 1000) * speed, flip = Number(query.get("flip") ?? 0), playing = (): Play => (flip ? (Math.floor(seconds() / flip) % 2 ? "chat" : "idle") : play), now = () => world(playing(), at, seconds())
const know = () => knowledge({ index: query.get("index") ?? "none", reading: Number(query.get("reading") ?? 0) }, seconds(), playing() !== "idle")
/** Read anew at every reading, so that the address can be changed while the page runs. */
const marked = (live: object) => {
  const as = { idle: ["idle", "idle"], read: ["reading", "prefill"], write: ["generating", "decoding"], load: ["loading", "idle"], off: ["asleep", "idle"] }[new URLSearchParams(location.search).get("mark") ?? ""]
  return as ? { live: { ...live, state: as[0], slots: { active: Number(as[1] !== "idle"), total: 4 } }, slots: [0, 1, 2, 3].map((id) => ({ id, n_ctx: 131072, is_processing: !id && as[1] !== "idle", state: id ? "idle" : as[1], ctx_used: 0 })) } : {}
}
const kind = (query.get("copies") ?? (play === "chat" || play === "experts" ? "busy" : "still")) as Copies, store = copyStore(kind), profile = profiler((query.get("profile") ?? "ready") as Show), caches = cacheStore(query.get("caches") ?? "up")
const setting = (key: string, group: string, label: string, value: number, max: number, unit: string, more: object = {}) => ({ key, group, label, help: label, type: "int", value, default: value, min: 0, max, step: 1, unit, hot: true, source: "engine", changed: false, ...more })
const settings = [setting("adapt-every", "cpu", "Windows between expert swaps", 8, 64, "windows"), setting("q2-cache-gib", "cpu", "Memory for 2-bit copies", kind === "shrink" ? 6 : kind === "empty" ? 0 : 24, 32, "GiB", { default: 8, changed: true, hot: !query.has("cold") }), setting("vram-reserve-mib", "gpu", "Free memory", 700, 4096, "MiB", { hot: false })]
document.documentElement.dataset.theme = query.get("theme") ?? "dark"
localStorage.setItem("basalt.theme", query.get("theme") ?? "dark")

const devices = guarded(query.get("guard") ?? "")
const json = (body: unknown) => new Response(JSON.stringify(body), { headers: { "Content-Type": "application/json" } })
window.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
  const path = new URL(input instanceof Request ? input.url : String(input), location.href).pathname
  if (path === "/api/state/stream") {
    let timer = 0
    const text = new TextEncoder(), body = new ReadableStream({
      start(c) {
        const send = () => { const { frame } = now(); c.enqueue(text.encode(`data: ${JSON.stringify({ ...frame, ...(query.has("guard") ? { hardware: { ...frame.hardware, guard: devices } } : {}), ...(query.has("heat") ? { hardware: { ...frame.hardware, ...(query.has("guard") ? { guard: devices } : {}), thermals: heated(query.get("heat")!).thermals, gpus: frame.hardware.gpus.map((g, i) => ({ ...g, throttle: heated(query.get("heat")!).throttle[i] })) } } : {}), live: { ...frame.live, indexing: know().now }, expert_copies: store.at(seconds()), ...marked(frame.live) })}\n\n`)) }
        send(); timer = window.setInterval(send, 1000)
        init?.signal?.addEventListener("abort", () => { clearInterval(timer); try { c.close() } catch { /* closed */ } })
      },
      cancel() { clearInterval(timer) },
    })
    return new Response(body, { headers: { "Content-Type": "text/event-stream" } })
  }
  if (path === "/api/logs") {
    // a few lines as the engine and the server write them
    const LINES = ["s0 read 23,104 tokens in 9.8 s (2,357 tok/s), 21,900 from the cache", "expert cache: 41 swaps, 3,372 slots on CUDA0, 6,408 on CUDA1", "s0 done 512 tokens at 88.4 tok/s, accepted 0.71", "conversation 7f21 written to disk, 113 MiB in 0.4 s", "slot 3 lent, 370 MiB go to the expert cache", "warning: a client closed its connection before the end"]
    const n = Math.floor((performance.now() - opened) / 1400) + 12, after = Number(new URL(String(input instanceof Request ? input.url : input), location.href).searchParams.get("after") ?? 0)
    return json({ last: n, lines: Array.from({ length: Math.max(0, n - after) }, (_, i) => after + i + 1).slice(-40).map((id) => ({ id, t: Date.now() / 1000 - (n - id) * 1.4, src: "eng", lvl: id % 6 === 5 ? "warn" : "info", msg: LINES[id % 6] })) })
  }
  if (path === "/v1/benchmarks" && init?.method !== "POST") return json({ available: true, runs: runs(query.get("bench") ?? "3") })
  if (path === "/v1/engine/guard") {
    const sent = init?.method === "POST" ? (JSON.parse(String(init.body)) as { set: Record<string, { mode: "auto" | "own" | "off"; hold?: number }> }).set : {}
    for (const d of devices) if (sent[d.id]) { d.mode = sent[d.id].mode; d.hold = d.mode === "off" ? null : sent[d.id].hold ?? d.auto; if (d.mode === "off") d.rest = 0 }
    return json({ devices, refused: "", least: 40 })
  }
  if (path === "/v1/engine/settings" && kind !== "off") {
    const sent = init?.method === "POST" ? (JSON.parse(String(init.body)) as { set: Record<string, number | null> }).set : {}
    for (const s of settings) if (s.key in sent) { s.value = sent[s.key] ?? s.default; s.changed = s.value !== s.default; if (s.key === "q2-cache-gib") store.resize(s.value) }
    return json({ applied: Object.keys(sent), settings })
  }
  if (path.startsWith("/v1/caches") && query.get("caches") !== "old") {
    if (init?.method !== "POST") return json(caches.list(seconds()))
    if (query.get("caches") === "refused") return new Response(JSON.stringify({ error: { message: "expert-profile: a request is running" } }), { status: 409 })
    return json(caches.reset((JSON.parse(String(init.body)) as { key: string }).key, seconds()))
  }
  if (path.startsWith("/v1/caches")) return new Response("{}", { status: 404 })
  if (path === "/v1/engine/experts" && query.has("caches")) return json(caches.matrix())
  if (path === "/v1/engine/profile") {
    const got = profile.answer(seconds(), init?.method === "POST" ? (JSON.parse(String(init.body)) as { windows: number }).windows : undefined)
    return got instanceof Response ? got : json(got)
  }
  if (path === "/v1/chat/completions" && query.has("profile")) {
    // a long reply that ends when the page lets go of it
    const text = new TextEncoder()
    return new Response(new ReadableStream({ start(c) {
      const timer = window.setInterval(() => c.enqueue(text.encode(`data: ${JSON.stringify({ choices: [{ delta: { content: "word " } }] })}\n\n`)), 100)
      init?.signal?.addEventListener("abort", () => { clearInterval(timer); c.error(new DOMException("aborted", "AbortError")) })
    } }), { headers: { "Content-Type": "text/event-stream" } })
  }
  if (path === "/v1/lora/aliases") return json({ base: "flash-next", missed_q2: true, aliases: [{ name: "flash-next", served: true, status: "live", adapters: [], defaults: {} }, { name: "coordinator", served: true, status: "live", adapters: ["swift"], defaults: kind === "unused" ? {} : { missed_q2: "all" } }] })
  if (path === "/v1/knowledge") return json(know().overview)
  if (path.startsWith("/v1/knowledge/sources/")) return json(know().detail(path.split("/")[4]) ?? {})
  if (path === "/v1/lora") return json({ adapters: [], operation: null })
  if (path === "/v1/lora/auto") return json({ job: null })
  if (path === "/v1/skills") return json({ skills: [] })
  if (path === "/v1/ple" || path === "/v1/helper") return new Response("{}", { status: 404 })
  if (path === "/v1/train") return json(now().overview)
  if (path === "/v1/train/jobs/job") return json(now().detail)
  return json({})
}) as typeof fetch

// What a frame of the picture costs: the graphics card's own time where the browser gives it, and the script's.
const cost = { gpu: 0, cpu: 0, frames: 0 }
Object.assign(window, { cost })
const open = HTMLCanvasElement.prototype.getContext, next = window.requestAnimationFrame.bind(window)
let gl: WebGL2RenderingContext | null = null, timer: { TIME_ELAPSED_EXT: number; GPU_DISJOINT_EXT: number } | null = null
const asked: WebGLQuery[] = [], mean = (old: number, now: number) => (old ? old * 0.95 + now * 0.05 : now)
HTMLCanvasElement.prototype.getContext = function (this: HTMLCanvasElement, kind: string, ...rest: unknown[]) {
  const got = (open as (...a: unknown[]) => unknown).call(this, kind, ...rest)
  if (kind === "webgl2") { gl = got as WebGL2RenderingContext | null; timer = gl?.getExtension("EXT_disjoint_timer_query_webgl2") ?? null; asked.length = 0 }
  return got
} as typeof open
window.requestAnimationFrame = (run) => next((t) => {
  const q = gl && timer && asked.length < 8 ? gl.createQuery() : null, began = performance.now()
  if (q) gl!.beginQuery(timer!.TIME_ELAPSED_EXT, q)
  run(t)
  if (q) { gl!.endQuery(timer!.TIME_ELAPSED_EXT); asked.push(q) }
  cost.cpu = mean(cost.cpu, performance.now() - began); cost.frames++
  while (gl && asked.length && gl.getQueryParameter(asked[0], gl.QUERY_RESULT_AVAILABLE)) {
    const ms = (gl.getQueryParameter(asked[0], gl.QUERY_RESULT) as number) / 1e6
    if (!gl.getParameter(timer!.GPU_DISJOINT_EXT) && ms > 0) cost.gpu = mean(cost.gpu, ms)
    gl.deleteQuery(asked.shift()!)
  }
})

const { default: App } = await import("../src/App")
createRoot(document.getElementById("root")!).render(<StrictMode><App /></StrictMode>)

if (!query.has("bare")) {
  const bar = document.createElement("nav"), link = (p: Play, a: At) => `<a style="text-decoration:${p === play && a === at ? "underline" : "none"}" href="?play=${p}&at=${a}&theme=${query.get("theme") ?? "dark"}">${p} ${a}</a>`
  bar.style.cssText = "position:fixed;z-index:99;left:0;right:0;bottom:0;display:flex;flex-wrap:wrap;gap:2px 12px;padding:4px 10px;font-size:12px;background:var(--surface);border-top:1px solid var(--line)"
  bar.innerHTML = [link("idle", "run"), `<a href="?play=idle&index=45&reading=3&theme=${query.get("theme") ?? "dark"}">indexing</a>`, link("chat", "run"), ...(["run", "start", "late", "paused", "back", "cycle"] as const).map((a) => link("experts", a)), ...(["lora", "pack"] as const).flatMap((p) => (["start", "run", "late", "end", "failed", "stopped"] as const).map((a) => link(p, a))),
    ...(["run", "cycle", "paused", "back"] as const).map((a) => link("beside", a))].join("")
  const said = document.createElement("b")
  bar.append(said); document.body.append(bar)
  setInterval(() => { said.textContent = `a frame: graphics card ${cost.gpu ? `${cost.gpu.toFixed(2)} ms` : "not told by this browser"}, script ${cost.cpu.toFixed(2)} ms` }, 500)
}
