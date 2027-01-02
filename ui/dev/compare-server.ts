/**
 * Comparisons on a made-up server, for the development page and the tests: it keeps them, runs the queue and sends the events as serve/comparisons.py does. What the aliases say is given by hand (`say`, `end`, ...)
 * or by `play`, which is called for each answer that begins.
 */
import type { Answer, Asked, Check, Fault, Queue, Row, Setting, Start, Whole } from "../src/features/compare/wire"

type Files = { name: string; type: string; bytes: string }[]
const ACTIVE = new Set(["reading", "writing", "checking", "paused"]), over = (s: string) => s === "done" || s === "stopped" || s === "failed", NONE = { prompt_tokens: null, tokens: null, thinking_tokens: null, answer_tokens: null }, FIRST = { try: 1, check: null, earlier: [], total: null, said: null, retries: null }
const json = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } })
class Refused extends Error {
  status: number; fields?: object
  constructor(status: number, message: string, fields?: object) { super(message); this.status = status; this.fields = fields }
}

export function comparisons({ models, base = "flash-next", slots = Infinity, was, play }: { models: string[]; /** What an alias is set to. */ was?(model: string): object; base?: string; /** So many answers are asked at once. */ slots?: number; play?(id: string, n: number, go: number): void }) {
  const all = new Map<string, Whole>(), files = new Map<string, Files>(), order: string[] = [], watchers = new Map<string, Set<ReadableStreamDefaultController<Uint8Array>>>(), goes = new Map<string, number>(), calls: { method: string; path: string; body: unknown }[] = [], text = new TextEncoder()
  let served = base, paused = false, request = false, away = false, count = 0, able = true, setting: Pick<Setting, "when_busy" | "limit"> = { when_busy: "share", limit: null }
  const WHY_NOT = "The engine that runs now cannot hold comparisons to a limit. A newer one can."
  const settingNow = (): Setting => ({ ...setting, can_limit: able, why_not: able ? null : WHY_NOT })

  const strip = (a: Answer) => { const { text: _, thinking: __, patch: ___, earlier, ...rest } = a; return { ...rest, earlier: earlier.map(({ text: _t, thinking: _k, patch: _p, ...t }) => t) } }
  const head = (w: Whole) => { const { answers: _, ...rest } = w; return { ...rest, place: placeOf(w) } }
  const placeOf = (w: Whole) => (w.state === "queued" ? order.filter((id) => all.get(id)!.state === "queued").indexOf(w.id) + 1 : null)
  const emit = (w: Whole, event: string, data: object) => { w.seq++; for (const c of watchers.get(w.id) ?? []) c.enqueue(text.encode(`event: ${event}\nid: ${w.seq}\ndata: ${JSON.stringify({ seq: w.seq, ...data })}\n\n`)) }
  const told = (w: Whole) => emit(w, "comparison", { comparison: head(w) })
  const answer = (w: Whole, a: Answer, cleared = false) => emit(w, "answer", { answer: strip(a), cleared })
  const now = () => Date.now() / 1000
  const row = (w: Whole): Row => {
    const counts = { all: w.answers.length, waiting: 0, reading: 0, writing: 0, checking: 0, paused: 0, done: 0, stopped: 0, failed: 0 }
    for (const a of w.answers) counts[a.state]++
    const ended = w.answers.filter((a) => a.check && (a.state === "done" || a.why === "faulty")), checked = w.kind === "text" ? null : { at_once: ended.filter((a) => a.check!.sound && a.try === 1).length, mended: ended.filter((a) => a.check!.sound && a.try > 1).length, partly: ended.filter((a) => a.check!.sound === null).length, faulty: ended.filter((a) => a.why === "faulty").length, no_browser: ended.filter((a) => !a.check!.browser).length, retries: w.answers.reduce((n, a) => n + a.try - 1, 0) }
    return { checked, ...head(w), prompt: w.asked.prompt.slice(0, 300), repeats: w.asked.repeats, temperature: w.asked.temperature, order: w.asked.order, files: w.asked.files.length, columns: w.columns.map((c) => ({ speed: c.speed ?? null, model: c.model, effort: c.effort, display: c.was.display, avatar: c.was.avatar })), counts, error: w.answers.find((a) => a.state === "failed")?.error ?? null } as Row
  }
  const runs = () => order.map((id) => all.get(id)!).find((w) => w.state !== "queued")
  const queue = (): Queue => { const r = runs(); return { setting: settingNow(), paused, running: r ? row(r) : null, waiting: order.map((id) => all.get(id)!).filter((w) => w.state === "queued").map(row) } }

  /** Does what may be done now: begins the next one, asks its answers, ends it. */
  function step() {
    let w = runs()
    if (!w && !paused && order.length) { w = all.get(order[0])!; w.state = "running"; w.why = null; w.started ??= now(); told(w) }
    for (const id of order) { const q = all.get(id)!; if (q.state === "queued") { const why = paused ? "hand" : "queue"; if (q.why !== why) { q.why = why; told(q) } } }
    if (!w) return
    if (w.answers.every((a) => over(a.state))) {
      w.state = w.answers.some((a) => a.state === "stopped") && !w.answers.some((a) => a.state === "done") ? "stopped" : "done"
      w.why = null; w.ended = now(); order.splice(order.indexOf(w.id), 1); told(w)
      for (const id of order) told(all.get(id)!)
      return step()
    }
    // share: the newest gives way; pause: all of them
    const alone = w.asked.order === "measured", still = paused ? "hand" : request ? alone ? "busy" : "request" : null, on = w.answers.filter((a) => ACTIVE.has(a.state)), gives = still && (still === "hand" || alone || setting.when_busy === "pause") ? on : still ? on.slice(-1) : []
    for (const a of on) {
      if (gives.includes(a) && a.why !== still) { a.state = "paused"; a.why = still; gaveWay.set(a, (gaveWay.get(a) ?? 0) + 1); answer(w, a) }
      if (!gives.includes(a) && a.state === "paused") { a.state = a.figures.tokens !== null ? "checking" : a.text || a.thinking ? "writing" : "reading"; a.why = null; answer(w, a) }
    }
    const state = still === "hand" || (still === "request" && setting.when_busy === "pause") ? "paused" : "running", why = state === "paused" || alone ? still : on.length && on.every((a) => a.why === "limit") ? "limit" : null
    if (w.state !== state || w.why !== why) { w.state = state; w.why = why; told(w) }
    const next = alone && !on.length ? w.answers.find((a) => a.state === "waiting") : undefined, waits = still === "busy" ? "busy" : null
    if (next && next.why !== waits) { next.why = waits; answer(w, next) }
    if (still) return
    for (const a of w.answers) {
      if (a.state !== "waiting" || w.answers.filter((b) => ACTIVE.has(b.state)).length >= (w.asked.order === "all" ? slots : 1)) continue
      if (alone && !w.measured_on) { w.measured_on = { cards: ["RTX 5080", "RTX 3090"], pack: "NVFP4-DQ8", release: "31e", mixed: false }; told(w) }
      a.state = "reading"; a.started = now(); answer(w, a)
      const key = `${w.id} ${a.n}`, go = (goes.get(key) ?? 0) + 1
      goes.set(key, go)
      play?.(w.id, a.n, go)
    }
  }
  const gaveWay = new Map<Answer, number>()
  /** The median of each alias, as its answers have a speed now. */
  function speeds(w: Whole) {
    if (w.asked.order !== "measured") return
    w.columns.forEach((c, i) => {
      const all = w.answers.filter((a) => a.column === i).flatMap((a) => a.speed?.rate ?? []).sort((a, b) => a - b), n = all.length
      c.speed = n ? { median: (all[(n - 1) >> 1] + all[n >> 1]) / 2, low: all[0], high: all[n - 1], of: n } : { median: null, low: null, high: null, of: 0 }
    })
    told(w)
  }
  const clear = (w: Whole, a: Answer, anew: Answer["anew"] = null) => { goes.set(`${w.id} ${a.n}`, (goes.get(`${w.id} ${a.n}`) ?? 0) + 1); Object.assign(a, { state: "waiting", why: null, text: "", thinking: "", by: a.try > 1 ? "patch" : null, patch: "", places: null, left_out: null, finish: null, error: null, anew, started: null, ended: null, figures: NONE, ...(a.try > 1 ? {} : { speed: null }) }); if (a.try === 1) gaveWay.delete(a); speeds(w); answer(w, a, true) }
  /** The try that is there becomes the last of those before. */
  const next = (a: Answer) => { a.earlier = [...a.earlier, { try: a.try, thinking: a.thinking, text: a.text, by: a.by, patch: a.patch, places: a.places, left_out: a.left_out, said: a.said, finish: a.finish, figures: a.figures, check: a.check }]; a.try++; a.check = null; a.said = null }
  /** One that was over is in the queue again. */
  const begin = (w: Whole) => { if (order.includes(w.id)) return; w.state = "queued"; w.why = "queue"; w.ended = null; order.splice(runs() ? 1 : 0, 0, w.id); told(w) }
  const gone = new Set<string>()
  const stop = (w: Whole, a: Answer) => { if (over(a.state)) return; Object.assign(a, { state: "stopped", why: null, ended: now() }); answer(w, a) }
  const blank = (n: number, c: number, r: number): Answer => ({ n, speed: null, column: c, repeat: r + 1, state: "waiting", why: null, thinking: "", text: "", by: null, patch: "", places: null, left_out: null, finish: null, error: null, anew: null, changed: [], ...FIRST, started: null, ended: null, figures: NONE })
  function add(s: Start & { by?: Whole["by"] }): Whole {
    const strange = s.aliases.filter((a) => !models.includes(a.model)).map((a) => a.model)
    if (!s.prompt?.trim()) throw new Refused(400, "A prompt is needed.")
    if (strange.length) throw new Refused(400, `Not served: ${strange.join(", ")}.`, { aliases: "not served" })
    const id = `c${String(++count).padStart(4, "0")}`, kept: Files = (s.files ?? []).map((p) => {
      const f = p as { type: string; from?: string; file?: number | { filename: string; file_data: string }; image_url?: { url: string }; filename?: string }
      if (f.type === "kept") return files.get(f.from!)![f.file as number]
      const url = f.image_url?.url ?? (f.file as { file_data: string }).file_data
      return { name: f.filename ?? (f.file as { filename: string }).filename, type: /^data:([^;,]*)/.exec(url)?.[1] ?? "", bytes: url.slice(url.indexOf(",") + 1) }
    })
    files.set(id, kept)
    const asked: Asked = { title: s.title || s.prompt.split("\n")[0].slice(0, 80), instruction: "", repeats: 1, order: "all", temperature: null, ...s, retries: (s.kind ?? "text") === "text" ? 0 : s.retries ?? 2, files: kept.map((f, i) => ({ name: f.name, type: f.type, size: atob(f.bytes).length, file: i })) }
    const w: Whole = {
      id, title: asked.title, kind: asked.kind, state: "queued", why: "queue", place: null, by: s.by ?? { who: "hand", chat: null }, at: now(), started: null, ended: null, seq: 0, base: served, asked, keywords: Array.from({ length: asked.repeats }, (_, r) => Array.from({ length: 5 }, (_, k) => `word ${r * 5 + k + 1}`)), columns: asked.aliases.map((a) => ({ model: a.model, effort: a.effort ?? null, was: { display: a.model, avatar: "", ...was?.(a.model) } })),
      answers: Array.from({ length: asked.repeats }, (_, r) => asked.aliases.map((_, c) => blank(asked.order === "measured" ? c * asked.repeats + r : r * asked.aliases.length + c, c, r))).flat().sort((a, b) => a.n - b.n), measured_on: null,
    }
    all.set(id, w)
    order.push(id)
    return w
  }

  function answered(method: string, path: string, query: URLSearchParams, body: Record<string, unknown>, signal?: AbortSignal | null): Response {
    const [, , , id = "", verb = "", n = "", what = ""] = path.split("/"), w = all.get(id)
    if (!id && method === "GET") {
      const q = query.get("q")?.toLowerCase(), limit = Number(query.get("limit") ?? 30), rows = [...all.values()].reverse().filter((r) => !q || `${r.title} ${r.asked.prompt}`.toLowerCase().includes(q)), from = query.get("before") ? rows.findIndex((r) => r.id === query.get("before")) + 1 : 0
      return json({ comparisons: rows.slice(from, from + limit).map(row), next: rows[from + limit] ? rows[from + limit - 1].id : null })
    }
    if (!id) { const made = add(body as never); step(); return json({ ...made, place: placeOf(made) }) }
    if (id === "queue") {
      if (verb === "pause" || verb === "resume") paused = verb === "pause"
      if (verb === "skip") {
        const r = runs()
        if (!r || order.length < 2) throw new Refused(409, "Nothing waits behind it.")
        for (const a of r.answers) if (!over(a.state) && a.state !== "waiting") clear(r, a, { why: "skipped", at: now(), times: 1 })
        r.state = "queued"; r.why = "queue"; order.splice(order.indexOf(r.id), 1); order.splice(1, 0, r.id); told(r)
      }
      step()
      return json(queue())
    }
    if (id === "setting") {
      const { when_busy, limit } = body as Partial<Setting>, most = limit?.unit === "percent" ? 50 : 1000
      if (limit && !(Number.isInteger(limit.value) && limit.value >= 1 && limit.value <= most)) throw new Refused(400, `The limit is a whole number from 1 to ${most}.`, { limit: `A whole number from 1 to ${most}.` })
      if (limit && !able) throw new Refused(409, WHY_NOT)
      setting = { when_busy: when_busy ?? setting.when_busy, limit: limit === undefined ? setting.limit : limit }
      step()
      return json(settingNow())
    }
    if (!w) throw new Refused(404, "No such comparison.")
    if (verb === "events") {
      let mine: ReadableStreamDefaultController<Uint8Array>
      const set = watchers.get(id) ?? new Set()
      watchers.set(id, set)
      return new Response(new ReadableStream<Uint8Array>({
        start(c) { mine = c; set.add(c); c.enqueue(text.encode(`event: snapshot\nid: ${w.seq}\ndata: ${JSON.stringify({ seq: w.seq, comparison: { ...w, place: placeOf(w) } })}\n\n`)); signal?.addEventListener("abort", () => { if (set.delete(c)) c.error(new DOMException("stopped", "AbortError")) }) },
        cancel() { set.delete(mine) },
      }), { headers: { "Content-Type": "text/event-stream" } })
    }
    if (verb === "files") { const f = files.get(id)![Number(n)]; return new Response(Uint8Array.from(atob(f.bytes), (c) => c.charCodeAt(0))) }
    if (verb === "delete") { all.delete(id); if (order.includes(id)) order.splice(order.indexOf(id), 1); emit(w, "gone", {}); for (const c of watchers.get(id) ?? []) c.close(); watchers.delete(id); step(); return json({ id, deleted: true }) }
    if (verb === "move") {
      const wait = order.filter((x) => all.get(x)!.state === "queued"), at = wait.indexOf(id), to = body.to === "first" ? 0 : body.to === "last" ? wait.length - 1 : at + (body.to === "up" ? -1 : 1)
      if (at < 0) throw new Refused(409, "Only one that waits can be moved.")
      wait.splice(at, 1); wait.splice(Math.max(0, to), 0, id)
      order.splice(0, order.length, ...order.filter((x) => !wait.includes(x)), ...wait)
      for (const x of wait) told(all.get(x)!)
      return json(queue())
    }
    if (verb === "aliases") {
      const { model, effort = null } = body as { model: string; effort?: string }, c = w.columns.length, n = w.answers.length
      if (!models.includes(model) || gone.has(model)) throw new Refused(400, `${model}: this server has no such alias`, { aliases: "not served" })
      if (c >= 6) throw new Refused(409, "a comparison has at most 6 aliases")
      w.columns = [...w.columns, { model, effort, was: { display: model, avatar: "", ...was?.(model) }, ...(served === w.base ? {} : { base: served }) }]
      w.asked = { ...w.asked, aliases: [...w.asked.aliases, { model, effort }] }
      w.answers = [...w.answers, ...Array.from({ length: w.asked.repeats }, (_, r) => blank(n + r, c, r))]
      if (served !== w.base && w.measured_on) w.measured_on = { ...w.measured_on, mixed: true }
      speeds(w)
      emit(w, "snapshot", { comparison: { ...w, place: placeOf(w) } }); begin(w)
    }
    if (verb === "set") { if (typeof body.title === "string") w.title = body.title; told(w) }
    if (verb === "pause" || verb === "resume") { if (w !== runs()) throw new Refused(409, "It does not run now."); paused = verb === "pause" }
    if (verb === "stop") for (const a of w.answers) stop(w, a)
    if (verb === "stop" && w.state === "queued") { w.state = "stopped"; w.why = null; w.ended = now(); order.splice(order.indexOf(id), 1); told(w) }
    if (verb === "answers") {
      const a = w.answers[Number(n)]
      if (what === "stop") stop(w, a)
      else if (what === "mend") {
        const said = String(body.said ?? "").trim()
        if (!over(a.state)) throw new Refused(409, "It is not over yet.")
        if (gone.has(w.columns[a.column].model)) throw new Refused(409, `${w.columns[a.column].model}: this server has no such alias`)
        if (!said) throw new Refused(400, "Say what is wrong.", { said: "say what is wrong" })
        if (a.text.trim()) next(a)
        Object.assign(a, { said, retries: a.try - 1 }); clear(w, a); begin(w)
      } else { if (!over(a.state)) throw new Refused(409, "It is not over yet."); Object.assign(a, FIRST); clear(w, a); begin(w) }
    }
    step()
    return json({ ...w, place: placeOf(w) })
  }

  const spent = (a: Answer) => { const all = [...a.earlier.map((t) => t.figures), a.figures], sum = (k: "tokens" | "thinking_tokens" | "answer_tokens") => all.reduce((v, f) => v + (f[k] ?? 0), 0); return { tokens: sum("tokens"), thinking_tokens: sum("thinking_tokens"), answer_tokens: sum("answer_tokens") } }
  const at = (id: string, n: number) => { const w = all.get(id); return w ? { w, a: w.answers[n] } : null }
  const more = (id: string, n: number, k: "text" | "thinking" | "patch", said: string) => { const f = at(id, n); if (!f || !ACTIVE.has(f.a.state)) return; if (f.a.state === "checking") return; if (f.a.state !== "writing") { f.a.state = "writing"; f.a.why = null; answer(f.w, f.a) } if (k === "text" && f.a.by === "patch" && f.a.places === null) { f.a.by = "file"; answer(f.w, f.a) } f.a[k] += said; emit(f.w, "text", { n, thinking: "", text: "", patch: "", [k]: said }) }
  return {
    calls,
    /** A `fetch` for its addresses; null for any other. */
    async handle(input: string, init: RequestInit = {}): Promise<Response | null> {
      const { pathname, searchParams } = new URL(input, "http://x"), method = init.method ?? "GET"
      if (!pathname.startsWith("/v1/comparisons")) return null
      if (away) throw new TypeError("Failed to fetch")
      const body = typeof init.body === "string" ? JSON.parse(init.body) as Record<string, unknown> : {}
      if (method === "POST") calls.push({ method, path: pathname, body })
      try { return answered(method, pathname, searchParams, body, init.signal) } catch (e) { if (e instanceof Refused) return json({ error: { message: e.message, ...(e.fields ? { fields: e.fields } : {}) } }, e.status); throw e }
    },
    get: (id: string) => all.get(id), queue, add(s: Parameters<typeof add>[0]) { const w = add(s); step(); return w.id },
    /** One from another day, as it was left. */
    old(s: Parameters<typeof add>[0], change: (w: Whole) => void) { const w = add(s); order.splice(order.indexOf(w.id), 1); Object.assign(w, { state: "done", why: null, started: w.at, ended: w.at }); change(w); return w.id },
    think: (id: string, n: number, t: string) => more(id, n, "thinking", t), say: (id: string, n: number, t: string) => more(id, n, "text", t),
    /** A retry writes its changes; they are put into the file, which comes all at once; or it was the whole file, which comes once more as text. */
    patch: (id: string, n: number, t: string) => more(id, n, "patch", t),
    patched(id: string, n: number, file: string, places: number, left_out = 0) { const f = at(id, n); if (!f || !ACTIVE.has(f.a.state)) return; f.a.places = places; f.a.left_out = left_out; more(id, n, "text", file) },
    instead(id: string, n: number) { const a = at(id, n)!.a; Object.assign(a, { by: "file", patch: "", thinking: "" }); answer(at(id, n)!.w, a, true) },
    end(id: string, n: number, { thinking = 10, answer: said = 30, finish = "stop", rate = 40, first = 1.8, why = null }: { thinking?: number; answer?: number; finish?: string; /** Of one that is measured. */ rate?: number | null; first?: number; why?: string | null } = {}) { const f = at(id, n); if (!f || !ACTIVE.has(f.a.state)) return; Object.assign(f.a, { why: null, finish, figures: { prompt_tokens: 812, tokens: thinking + said, thinking_tokens: thinking, answer_tokens: said }, ...(f.w.kind === "text" ? { state: "done", ended: now() } : { state: "checking" }) }); if (f.w.kind === "text") f.a.total = spent(f.a); if (f.w.asked.order === "measured" && f.a.try === 1) { f.a.speed = { rate, why, interrupted: gaveWay.get(f.a) ?? 0, first_s: first, read: 812, reused: 0 }; speeds(f.w) } answer(f.w, f.a); step() },
    /** A page or drawing at its end was checked: sound, faulty and back to its alias, or faulty for good. */
    check(id: string, n: number, errors: Partial<Fault>[] = [], browser = true, gaps: string[] = [], notes: string[] = []) {
      const f = at(id, n)
      if (f?.a.state !== "checking") return
      const { w, a } = f, check: Check = { sound: errors.length ? false : gaps.length ? null : true, browser, gaps, errors: errors.map((e) => ({ kind: "script", text: "", line: null, source: null, ...e })), notes }
      // what did not fit may be what was missing: the whole file, in the same try; all but the text is sent once more
      if (check.sound === false && a.left_out) { Object.assign(a, { by: "file", text: "", places: null, left_out: null, finish: null, state: "waiting", figures: NONE }); answer(w, a, true); a.state = "reading"; answer(w, a); emit(w, "text", { n, thinking: a.thinking, text: "", patch: a.patch }); return play?.(w.id, n, goes.get(`${w.id} ${n}`)!) }
      a.check = check
      if (check.sound !== false) Object.assign(a, { state: "done", total: spent(a), ended: now() })
      else if (a.try > (a.retries ?? w.asked.retries)) Object.assign(a, { state: "failed", why: "faulty", error: `Still faulty after ${a.try - 1} retries.`, total: spent(a), ended: now() })
      else { next(a); clear(w, a); return step() }
      answer(w, a); step()
    },
    fail(id: string, n: number, error: string) { const f = at(id, n); if (!f) return; Object.assign(f.a, { state: "failed", why: null, error, ended: now() }); answer(f.w, f.a); step() },
    /** It was cut, and is asked again from its start. */
    cut(id: string, n: number, why: "restart" | "dropped") { const f = at(id, n)!; clear(f.w, f.a, { why, at: now(), times: 1 }); step() },
    /** Another request runs, or is done. */
    busy(on: boolean) { request = on; step() },
    /** The setting for all, as it is changed elsewhere; `can`: whether the engine can keep to a limit. */
    set(change: Partial<Setting>, can = true) { setting = { ...setting, ...change }; able = can; step() },
    /** An answer rests to keep to the limit, or goes on. */
    rests(id: string, n: number, on: boolean) { const f = at(id, n)!; f.a.why = on ? "limit" : null; answer(f.w, f.a); step() },
    /** Whether this answer goes on now, and is still the one that began as number `go`. */
    writes: (id: string, n: number, go: number) => goes.get(`${id} ${n}`) === go && !over(at(id, n)?.a.state ?? "done"), still: (id: string, n: number) => at(id, n)?.a.state === "paused" || at(id, n)?.a.why === "limit",
    /** This alias is not served any more. */
    drop(model: string) { gone.add(model) },
    /** Another model is in use now. */
    serve(model: string) { served = model },
    /** The server is away: every connection breaks and none is made. */
    away(on: boolean) { away = on; if (on) for (const set of watchers.values()) { for (const c of set) c.error(new TypeError("network error")); set.clear() } },
  }
}
