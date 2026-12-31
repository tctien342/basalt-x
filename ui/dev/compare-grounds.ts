// The backgrounds' part of a made-up server: it "writes" one of a few small programs, mends and keeps versions. For the dev page and the tests.
import type { Setting, Version, Whole } from "../src/features/compare/poster/own"

/** Paper boats on still water; `bad`: with letters that cannot be read, `broken`: with an error in line 6. */
export const boats = (sails: string, fault: "" | "bad" | "broken" = ""): string => `// Paper boats
function ground(x, at) {
  const { w, h } = at
  const water = x.createLinearGradient(0, 0, 0, h)
  water.addColorStop(0, "${fault === "bad" ? "#637a80" : "#12343f"}"); water.addColorStop(1, "${fault === "bad" ? "#687f85" : "#06161c"}")
  x.fillStyle = water; x.fillRect(0, 0, w, h)${fault === "broken" ? "; x.fillBoat()" : ""}
  // ripples, stronger further away from the words
  for (let y = 12; y < h; y += 15) for (let i = 0; i < w; i += 60) {
    const far = Math.min(1, at.away(i, y) / 160)
    x.strokeStyle = "rgb(150 205 214 / " + 0.4 * far * at.random() + ")"; x.lineWidth = 2
    x.beginPath(); x.moveTo(i, y); x.quadraticCurveTo(i + 30, y - 9, i + 60, y); x.stroke()
  }
  const boat = (cx, cy, s) => {
    x.save(); x.translate(cx, cy); x.rotate((at.random() - 0.5) * 0.24); x.scale(s, s)
    x.fillStyle = "${sails}"; x.beginPath(); x.moveTo(0, -46); x.lineTo(28, 0); x.lineTo(-28, 0); x.fill()
    x.fillStyle = "#f1e6d2"; x.beginPath(); x.moveTo(-54, -14); x.lineTo(54, -14); x.lineTo(30, 16); x.lineTo(-30, 16); x.fill()
    x.fillStyle = "rgb(0 0 0 / 0.18)"; x.beginPath(); x.moveTo(0, -14); x.lineTo(54, -14); x.lineTo(30, 16); x.fill()
    x.restore()
  }
  for (let i = 0; i < 60; i++) {
    const cx = at.random() * w, cy = at.random() * h
    if (at.away(cx, cy) > 120) boat(cx, cy, 0.5 + at.random() * 0.8)
  }
  return { accent: "${sails}" }
}
`
const json = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } })
export function grounds({ some = false, gone = false, poor = false, rest = () => Promise.resolve() }: { some?: boolean; gone?: boolean; poor?: boolean; rest?(ms: number): Promise<unknown> } = {}) {
  const setting: Setting = { alias: gone ? "flash-painter" : null, writer: "flash-base", gone, tries: 5 }, all: Whole[] = [], codes = new Map<string, string[]>()
  let seq = 1, now = 1767150000
  const touch = (w: Whole) => { seq++; w.changed = ++now; w.writer = w.alias ?? setting.writer }
  function add(w: Whole, code: string, by: Version["by"], asked: string, faults: Version["faults"] = []) {
    const list = codes.get(w.id)!
    list.push(code)
    w.versions = [...w.versions, { number: list.length, by, alias: by === "model" ? w.writer : null, asked, at: ++now, sound: !faults.length, faults, seen: false }]
    w.version = list.length; w.code = code; w.look = by === "model" && !faults.length; touch(w)
  }
  function make(prompt: string, name: string, alias: string | null, tries: number): Whole {
    const w: Whole = { id: `g${all.length + 1}`, name, prompt, alias, writer: alias ?? setting.writer, missing: null, state: "waiting", why: null, error: null, wish: prompt, written: 0, thought: 0, mended: 0, tries, version: null, look: false, at: ++now, changed: ++now, code: null, text: "", versions: [] }
    codes.set(w.id, []); all.unshift(w); touch(w)
    return w
  }
  /** One answer: thinking, writing, the check. */
  async function write(w: Whole, state: "writing" | "mending", code: string, asked: string) {
    const go = {}, alive = () => turns.get(w.id) === go
    turns.set(w.id, go); w.state = state; w.why = null; w.error = null; w.written = w.thought = 0; w.text = ""; touch(w)
    for (let i = 0; i < 4 && alive(); i++) { await rest(300); if (alive()) { w.thought += 610; touch(w) } }
    for (let i = 0; i < code.length && alive(); i += 160) { w.text = code.slice(0, i + 160); w.written = w.text.length; touch(w); await rest(120) }
    if (!alive()) return
    w.state = "checking"; w.text = ""; touch(w); await rest(400)
    if (!alive()) return
    w.name ||= "Paper boats"; w.state = "done"; add(w, code, "model", asked)
  }
  const turns = new Map<string, object>()
  if (some) {
    for (const [prompt, sails, name] of [["Paper boats on still water", "#e8a13c", "Paper boats"], ["The same at night, with red sails", "#ff7a5c", "Red sails"]]) { const w = make(prompt, name, null, 5); add(w, boats(sails), "model", prompt); w.look = false; w.state = "done" }
    const w = all[0]; add(w, boats("#9ad0c2"), "model", "Green sails"); w.look = false
  }
  return async function handle(path: string, init?: RequestInit): Promise<Response | null> {
    if (!path.startsWith("/v1/grounds")) return null
    const [, , , id, verb, n] = path.split("/"), body = init?.method === "POST" ? JSON.parse(String(init.body ?? "{}")) as Record<string, unknown> : null, bad = (message: string, status = 409) => json({ error: { message } }, status)
    if (!id && !body) return json({ grounds: all.map(({ code: _c, text: _t, versions: _v, ...row }) => row), setting, seq })
    if (!id) { const w = make(String(body!.prompt), String(body!.name ?? ""), (body!.alias as string) ?? null, Number(body!.tries ?? setting.tries)); void write(w, "writing", boats("#e8a13c", poor ? "bad" : ""), w.prompt); return json(w) }
    if (id === "setting") { Object.assign(setting, body); if (body!.alias !== undefined) { setting.writer = setting.alias ?? "flash-base"; setting.gone = false } for (const w of all) touch(w); return json(setting) }
    const w = all.find((o) => o.id === id)
    if (!w) return bad("There is no such background.", 404)
    if (verb === "versions") return json({ ...w.versions[Number(n) - 1], code: codes.get(id)![Number(n) - 1] })
    if (!body) return json(w)
    const busy = ["waiting", "writing", "checking", "mending"].includes(w.state)
    if (verb === "stop") { turns.delete(id); if (busy) { w.state = "stopped"; w.text = ""; touch(w) } return json(w) }
    if (verb === "delete") { turns.delete(id); all.splice(all.indexOf(w), 1); seq++; return json({ id, deleted: true }) }
    if (verb === "seen") {
      if (w.version !== body.version || !w.look) return json(w)
      const v = w.versions.at(-1)!; w.look = false; v.seen = true; v.faults = body.faults as Version["faults"]; v.sound = !v.faults.length; touch(w)
      if (v.faults.length) { if (w.mended < w.tries) { w.mended++; void write(w, "mending", boats("#e8a13c", poor ? "bad" : ""), "Mending") } else { w.state = "failed"; w.why = "faulty"; w.error = "It still has a fault."; touch(w) } }
      return json(w)
    }
    if (busy && !(verb === "save" && body.code === undefined)) return bad("Stop it first.")
    if (verb === "save") { if (body.name !== undefined) w.name = String(body.name); if (body.alias !== undefined) w.alias = body.alias as string | null; if (body.tries !== undefined) w.tries = Number(body.tries); if (body.code !== undefined) { w.state = "done"; add(w, String(body.code), "hand", "") } touch(w) }
    if (verb === "back") { w.state = "done"; add(w, codes.get(id)![Number(body.version) - 1], "back", `Version ${body.version}`) }
    if (verb === "mend") { w.mended = 0; void write(w, "mending", boats("#e8a13c"), "Mending") }
    if (verb === "change") { if (body.code !== undefined && body.code !== w.code) add(w, String(body.code), "hand", ""); w.mended = 0; w.wish = String(body.prompt); void write(w, "writing", boats("#c9d66b"), w.wish) }
    return json(w)
  }
}
