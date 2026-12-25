/**
 * The Overview on a made-up engine, to work on the training show: http://localhost:5180/dev/show.html?play=lora&at=run
 * Only `index.html` is built, so this page is never shipped. `play`, `at`: see engine.ts. `theme=light`, `speed=4`, `bare` (no bar).
 * The bar tells what a frame costs: open it full screen on an ordinary laptop after a change to the picture.
 */
import { StrictMode } from "react"
import { createRoot } from "react-dom/client"

import { world, type At, type Play } from "./engine"
import "../src/index.css"

const query = new URLSearchParams(location.search), play = (query.get("play") ?? "lora") as Play, at = (query.get("at") ?? "run") as At
const speed = Number(query.get("speed") ?? 1), opened = performance.now(), now = () => world(play, at, ((performance.now() - opened) / 1000) * speed)
document.documentElement.dataset.theme = query.get("theme") ?? "dark"
localStorage.setItem("basalt.theme", query.get("theme") ?? "dark")

const json = (body: unknown) => new Response(JSON.stringify(body), { headers: { "Content-Type": "application/json" } })
window.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
  const path = new URL(input instanceof Request ? input.url : String(input), location.href).pathname
  if (path === "/api/state/stream") {
    let timer = 0
    const text = new TextEncoder(), body = new ReadableStream({
      start(c) {
        const send = () => c.enqueue(text.encode(`data: ${JSON.stringify(now().frame)}\n\n`))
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
  bar.innerHTML = [link("idle", "run"), link("chat", "run"), ...(["run", "start", "late", "paused", "back", "cycle"] as const).map((a) => link("experts", a)), ...(["lora", "pack"] as const).flatMap((p) => (["start", "run", "late", "end", "failed", "stopped"] as const).map((a) => link(p, a))),
    ...(["run", "cycle", "paused", "back"] as const).map((a) => link("beside", a))].join("")
  const said = document.createElement("b")
  bar.append(said); document.body.append(bar)
  setInterval(() => { said.textContent = `a frame: graphics card ${cost.gpu ? `${cost.gpu.toFixed(2)} ms` : "not told by this browser"}, script ${cost.cpu.toFixed(2)} ms` }, 500)
}
