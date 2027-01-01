/**
 * The Comparison page on a made-up server that runs the queue: http://localhost:5180/dev/compare.html#/compare
 * Only `index.html` is built, so this page is never shipped. `theme=light`; `n=4`: so many aliases are chosen; `kind=text|html|svg`; `times=3`; `games`: the pages are games that never stand still, `heavy`: one of them takes all the time of its thread; `speed=3`: so many times faster; `go`: one is started at once;
 * `places=2`: the engine has so many places, the others wait; `fail`: the second alias ends with an error; `cut`: the first one ends at its token limit; `endless`: the second page has a script that never ends;
 * `hide`: with hidden names; `long`: a long prompt; `queue=5`: so many more wait; `old=60`: a history; `paused`: by hand after a moment; `busy=share|pause`: a request comes after a moment; `limit=10`: percent of the engine's time, `rate=10`: tokens a second, `unable`: the engine cannot keep to one; `rests` with `go`: all rest after a moment; `anew`: the first answer was asked again;
 * `faulty`: some pages have an error at first, one of them to the end, one uses what the checker cannot try; `file`: a picture goes with it; `measured`: the speed is measured, `norate`: one answer has none; `misfit` with `faulty`: a part of each patch does not fit; `away`: the server is lost after a moment, for some seconds;
 * `same`: one alias again and again, each time it thinks another way;
 * `other`: another model is in use once it was started, so an alias that is added is of that one (`other=NAME`: called so);
 * `grounds`: three own backgrounds are there, `gone`: the alias for them is not there any more, `poor`: what is written has faults that never go.
 */
import { StrictMode } from "react"
import { createRoot } from "react-dom/client"

import { games } from "./compare-games"
import { made as madeUp } from "./compare-outputs"
import { grounds } from "./compare-grounds"
import { comparisons } from "./compare-server"
import { world } from "./engine"
import "../src/index.css"

const query = new URLSearchParams(location.search), played = query.has("games") ? games(query.has("heavy")) : null
const made: typeof madeUp = (kind, hand) => (played && kind === "html" ? { thinking: "", text: played[hand % played.length] } : madeUp(kind, hand))
const theme = query.get("theme") ?? "dark", speed = Number(query.get("speed") ?? 1), places = Number(query.get("places") ?? 5)
document.documentElement.dataset.theme = theme
localStorage.setItem("basalt.theme", theme)
const NAMES = [["flash-base", "The model as it is."], ["flash-coder", "For work on code: short answers, low temperature."], ["flash-writer", "Vietnamese prose with an adapter of its own."], ["flash-uncen", "Answers without refusing."], ["flash-agent", "For agents with many tools."], ["flash-teacher", "Explains step by step."]]
const kind = query.get("kind"), n = Number(query.get("n") ?? 0)
if (n || kind) localStorage.setItem("basalt.compare", JSON.stringify({ kind: kind ?? "text", times: Number(query.get("times")) || 1, way: query.has("measured") ? "measured" : "all", temperature: query.has("temp") ? Number(query.get("temp")) : null, picks: Array.from({ length: n || 2 }, (_, i) => (query.has("same") ? { model: NAMES[0][0], effort: ["medium", "none", "xhigh", "", "high", "low"][i % 6] } : { model: NAMES[i % NAMES.length][0], effort: i === 2 ? "none" : "" })) }))
const json = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } })
const rest = (ms: number) => new Promise((r) => setTimeout(r, ms / speed))
const WAS: Record<string, object> = { "flash-coder": { defaults: { reasoning_effort: "high", temperature: 0.2 }, adapters: [{ id: "coder-lora", strength: 1 }] }, "flash-writer": { defaults: { reasoning_effort: "high", temperature: 0.9, expert_mode: "auto-192" }, adapters: [{ id: "vietnamese-natural", strength: 0.8 }] } }
const server = comparisons({ models: NAMES.map(([id]) => id), slots: places, was: (m) => (query.has("alike") ? {} : WAS[m] ?? { defaults: { reasoning_effort: "high", temperature: 0.6 }, adapters: [] }), play: (id, n, go) => void play(id, n, go) })

server.set({ when_busy: query.get("busy") === "pause" ? "pause" : "share", limit: query.has("limit") ? { unit: "percent", value: Number(query.get("limit")) } : query.has("rate") ? { unit: "tokens", value: Number(query.get("rate")) } : null }, !query.has("unable"))

/** One answer: it reads, thinks and writes; it stands still while the server holds it. */
async function play(id: string, n: number, go: number) {
  const w = server.get(id)!, { column, repeat } = w.answers[n], round = repeat - 1, hand = Math.max(0, NAMES.findIndex(([m]) => m === w.columns[column].model)), what = w.asked.kind, { thinking, text } = made(what, hand), pace = [58, 71, 84, 50, 66, 78][hand], alive = () => server.writes(id, n, go)
  const wait = async (ms: number) => { await rest(ms); while (server.still(id, n)) await new Promise((r) => setTimeout(r, 60)) }
  await wait(500 + hand * 90)
  // some four characters a token; several tokens go into one step, as timers are not finer
  const step = what === "text" ? 8 : 22
  for (let i = 0; i < thinking.length && alive(); i += step) { server.think(id, n, thinking.slice(i, i + step)); await wait((step / 4 / pace) * 1000) }
  if (query.has("fail") && column === 1 && alive()) return server.fail(id, n, "The engine ran out of room for this conversation.")
  // what is wrong at first, and goes with each retry: one line after the other
  const spoilt = (t: number) => { const bad = what === "svg" ? ["<!-- wheels -->", "<!-- the bird -->"] : ['<link href="https://fonts.googleapis.com/css2?family=Lora" rel="stylesheet">', '<meta name="theme" content="draft">'], head = /<svg[^>]*>|<head>|<title>/.exec(text)!; return text.replace(head[0], () => `${head[0]}${head[0] === "<title>" ? "" : "\n"}${what === "svg" || head[0] !== "<title>" ? bad.slice(Math.min(2, t - 1)).join("\n") : ""}`) }
  const now = w.answers[n].try, mends = w.answers[n].by === "patch" && column === 1 && spoilt(now - 1) !== spoilt(now)
  if (mends) {
    const gone = spoilt(now - 1).split("\n"), lines = spoilt(now).split("\n"), from = gone.findIndex((l, i) => l !== lines[i]), changes = `<<<<<<< SEARCH\n${gone.slice(from - 1, from + 3).join("\n")}\n=======\n${[gone[from - 1], ...gone.slice(from + 1, from + 3)].join("\n")}\n>>>>>>> REPLACE\n`
    for (let i = 0; i < changes.length && alive(); i += 6) { server.patch(id, n, changes.slice(i, i + 6)); await wait(90 / Math.min(speed, 2)) }
    if (alive()) server.patched(id, n, spoilt(now), 1, query.has("misfit") ? 1 : 0)
    if (alive()) server.end(id, n, { thinking: 30, answer: 60 })
  }
  const said = mends ? "" : query.has("faulty") && column === 1 && what !== "text" ? spoilt(now) : query.has("endless") && column === 1 ? text.replace("<script>", "<script>while (true) {}\n") : text
  for (let i = 0; i < said.length && alive(); i += step) { server.say(id, n, said.slice(i, i + step)); await wait((step / 4 / pace) * 1000 * (what === "html" ? 0.35 : 1)) }
  if (alive() && !mends) server.end(id, n, { thinking: Math.round((thinking.length / 4) * (1 + round * 0.7)), answer: Math.round(said.length / 3.6) + round * 41, finish: query.has("cut") && column === 0 ? "length" : "stop", rate: query.has("norate") && column === 1 && round === 1 ? null : Math.round((pace * 0.7 - (round ? 0 : 1.9) + round * 0.4) * 10) / 10, why: query.has("norate") && column === 1 && round === 1 ? "The engine gave no time for it" : null, first: 1.4 + hand * 0.3 })
  if (what === "text") return
  await rest(900)
  const tried = w.answers[n].try, bad = query.has("faulty") && ((column === 1 && tried < 3 - round) || (column === 2 && round < 2))
  if (alive()) server.check(id, n, bad ? [{ kind: "script", text: "Uncaught TypeError: Cannot read properties of null (reading 'getContext')", line: 41, source: "const ctx = document.getElementById('cup').getContext('2d')" }, ...(tried < 2 ? [{ kind: "outside" as const, text: "https://fonts.googleapis.com/css2?family=Lora", line: 7, source: "<link href=\"https://fonts.googleapis.com/css2?family=Lora\" rel=\"stylesheet\">" }] : [])] : [], column !== 3, query.has("faulty") && column === 0 && round === 0 ? ["WebGL"] : [], query.has("faulty") && column > 0 ? ["asks for a font from the internet; without it another one is shown"] : [])
}
const flow = (lines: AsyncIterable<unknown> | Iterable<unknown>, stay = false, signal?: AbortSignal | null) => new Response(new ReadableStream({
  async start(c) {
    let over = false
    signal?.addEventListener("abort", () => { over = true; try { c.error(new DOMException("stopped", "AbortError")) } catch { /* it was at its end */ } })
    for await (const l of lines) { if (over) return; c.enqueue(new TextEncoder().encode(`data: ${JSON.stringify(l)}\n\n`)) }
    if (!stay && !over) c.close()
  },
}), { headers: { "Content-Type": "text/event-stream" } })
const real = window.fetch.bind(window), backgrounds = grounds({ some: query.has("grounds"), gone: query.has("gone"), poor: query.has("poor"), rest })
window.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
  const { pathname: path, search } = new URL(input instanceof Request ? input.url : String(input), location.href), mine = await server.handle(path + search, init)
  if (mine) return mine
  const ground = await backgrounds(path, init)
  if (ground) return ground
  if (path.startsWith("/fonts/")) return real(input, init)
  if (path === "/api/state/stream") return flow([world("idle", "run", 0).frame], true)
  if (path === "/v1/models") return json({ data: NAMES.map(([id], i) => ({ id, adapters: i ? [] : undefined, reasoning: { supported_efforts: ["xhigh", "medium", "low", "none"], default_effort: i === 2 ? "none" : "xhigh" } })) })
  if (path === "/v1/lora/aliases") return json({ base: "flash-base", r_cap: 64, arena: [], aliases: NAMES.map(([name, about]) => ({ name, about })) })
  return json({}, path.startsWith("/v1/") || path.startsWith("/api/") ? 404 : 200)
}) as typeof fetch

const { EXAMPLES, NOTES } = await import("../src/features/compare/domain")
// a history, the newest last night: whole ones, some with a failure, one by the web agent, one stopped
const TITLES = ["A coffee shop's page", "Vì sao trời xanh?", "A pelican riding a bicycle", "Pomodoro timer", "Email báo dự án trễ", "Lantern street in Hội An", "Find the bug", "Bảng điều khiển trà sữa"]
for (let i = Number(query.get("old") ?? 0); i > 0; i--) {
  const kinds = ["html", "text", "svg", "html", "text", "svg", "text", "html"] as const, k = (i * 5) % 8, what = kinds[k], size = 2 + (i % 5)
  server.old({ prompt: EXAMPLES[what][i % 4].prompt, title: `${TITLES[k]}${i > 8 ? ` ${i}` : ""}`, kind: what, instruction: NOTES[what], repeats: 1 + (i % 3), temperature: i % 4 === 1 ? 0 : null, order: i % 4 === 3 ? "measured" : "all", aliases: Array.from({ length: size }, (_, c) => ({ model: NAMES[(c + i) % 6][0] })), by: i % 4 === 2 ? { who: "agent", chat: "tea" } : undefined }, (w) => {
    w.at = Date.now() / 1000 - i * 5400; w.started = w.at + 60; w.ended = w.at + 900
    for (const a of w.answers) { const m = made(what, a.column); Object.assign(a, { state: "done", finish: "stop", ...m, figures: { prompt_tokens: 900, tokens: 700 + a.n * 90, thinking_tokens: 200 + a.n * 30, answer_tokens: 500 + a.n * 60 }, ...(what === "text" ? {} : { check: { sound: true, browser: true, errors: [], notes: [] } }) }) }
    if (what !== "text" && i % 3 === 0) w.answers[0].try = 3
    if (i % 5 === 3) Object.assign(w.answers[1], { state: "failed", text: "", error: "The alias flash-coder is gone.", figures: { prompt_tokens: null, tokens: null, thinking_tokens: null, answer_tokens: null } })
    if (i % 4 === 3) w.columns.forEach((c, k) => { const v = 52.4 - k * 6.3; c.speed = { median: v, low: v - 1.2, high: v + 0.8, of: w.asked.repeats } })
    if (i % 11 === 7) { w.state = "stopped"; for (const a of w.answers.slice(1)) a.state = "stopped" }
  })
}
const { default: App } = await import("../src/App")
createRoot(document.getElementById("root")!).render(<StrictMode><App /></StrictMode>)
if (query.has("go")) {
  const { compare } = await import("../src/features/compare/store"), soon = (ms: number, f: () => void) => setTimeout(f, ms / speed)
  await compare.open()
  if (query.has("file")) { const c = Object.assign(document.createElement("canvas"), { width: 320, height: 200 }), x = c.getContext("2d")!; x.fillStyle = "#d97a4a"; x.fillRect(0, 0, 320, 200); x.fillStyle = "#fff4e0"; x.beginPath(); x.arc(220, 80, 46, 0, 7); x.fill(); await compare.attach([new File([await new Promise<Blob>((r) => c.toBlob((b) => r(b!)))], "evening.png", { type: "image/png" })]) }
  compare.write(query.has("long") ? Array(9).fill(EXAMPLES[compare.get().kind][0].prompt).join(" ") : EXAMPLES[compare.get().kind][0].prompt)
  const id = (await compare.start())!
  if (query.has("hide")) compare.hide(true)
  if (query.has("other")) server.serve(query.get("other") || "agnes-3.1-pro")
  for (let i = 0; i < Number(query.get("queue") ?? 0); i++) { const k = (["html", "svg", "text"] as const)[i % 3]; server.add({ prompt: EXAMPLES[k][(i + 1) % 4].prompt, title: EXAMPLES[k][(i + 1) % 4].title, kind: k, instruction: NOTES[k], repeats: 1 + (i % 3), aliases: NAMES.slice(0, 2 + (i % 4)).map(([model]) => ({ model })), by: i === 1 ? { who: "agent", chat: "tea" } : undefined }) }
  if (!query.has("stay")) location.hash = `#/compare/${id}`
  if (query.has("anew")) soon(2500, () => server.cut(id, 0, "restart"))
  if (query.has("paused")) soon(6000, () => void compare.act(id, "pause"))
  if (query.has("busy")) { soon(6000, () => server.busy(true)); if (query.has("goes")) soon(9000, () => server.busy(false)) }
  if (query.has("rests")) soon(6000, () => server.get(id)!.answers.forEach((a) => server.rests(id, a.n, true)))
  if (query.has("away")) { soon(6000, () => server.away(true)); if (query.has("goes")) setTimeout(() => server.away(false), 6000 / speed + 2500) }
}
