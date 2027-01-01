/** The server's queue of comparisons, made up, as far as the agent's tools ask it (serve/comparisons.py): one runs at a time, and `step` ends one answer of it. */
type Any = Record<string, any>
export function comparisonsServer(answerOf: (model: string, repeat: number, kind: string) => Any = (model, repeat) => ({ text: `${model} says ${repeat}` })) {
  const all: Any[] = []
  let paused = false, nth = 0
  const setting: Any = { when_busy: "share", limit: null, can_limit: true, why_not: null }
  const waiting = () => all.filter((c) => c.state === "queued")
  const settle = () => {
    if (!paused && !all.some((c) => c.state === "running")) { const next = waiting()[0]; if (next) next.state = "running" }
    waiting().forEach((c, i) => { c.place = i + 1; c.why = paused ? "hand" : "queue" })
    for (const c of all) if (c.state !== "queued") { c.place = null; c.why = c.state === "paused" ? "hand" : null }
  }
  const counts = (c: Any) => Object.fromEntries([["all", c.answers.length], ...["waiting", "reading", "writing", "checking", "paused", "done", "stopped", "failed"].map((s) => [s, c.answers.filter((a: Any) => a.state === s).length])])
  const checked = (c: Any) => {
    const over = c.answers.filter((a: Any) => a.check), of = (f: (a: Any) => boolean) => over.filter(f).length
    return c.kind === "text" ? null : { at_once: of((a) => a.check.sound && a.try === 1), mended: of((a) => a.check.sound && a.try > 1), faulty: of((a) => a.why === "faulty"), partly: of((a) => a.check.sound === null), no_browser: of((a) => !a.check.browser), retries: over.reduce((n: number, a: Any) => n + a.try - 1, 0) }
  }
  const row = (c: Any): Any => ({ ...Object.fromEntries(["id", "title", "kind", "state", "why", "place", "at", "by", "order"].map((k) => [k, c[k]])), repeats: c.asked.repeats, files: c.asked.files?.length ?? 0, prompt: c.asked.prompt.slice(0, 300),
    columns: c.columns, counts: counts(c), error: c.answers.find((a: Any) => a.error)?.error ?? null, retries: c.asked.retries ?? 2, checked: checked(c) })
  const add = ({ by, ...asked }: Any) => {
    const c: Any = { id: `c${String(++nth).padStart(11, "0")}`, title: asked.title ?? asked.prompt.split("\n")[0], kind: asked.kind, state: "queued", at: 1798650000 + nth * 60, by, order: asked.order ?? "all", asked, measured_on: null,
      columns: asked.aliases.map((a: Any) => ({ model: a.model, effort: a.effort ?? null, display: "", avatar: "", speed: asked.order === "measured" ? { median: null, low: null, high: null, of: 0 } : null })),
      answers: Array.from({ length: asked.repeats * asked.aliases.length }, (_, n) => ({ n, ...(asked.order === "measured" ? { column: Math.floor(n / asked.repeats), repeat: n % asked.repeats + 1 } : { column: n % asked.aliases.length, repeat: Math.floor(n / asked.aliases.length) + 1 }), speed: null, state: "waiting", text: "", figures: {}, changed: [], try: 1, check: null, earlier: [], total: null })) }
    all.push(c)
    return c
  }
  /** Made-up speeds: 40, 41, 42 for the first alias, ten less for each next one. */
  const measure = (c: Any, a: Any) => {
    a.speed ??= { rate: 39 + a.repeat - 10 * a.column, why: null, interrupted: 0, first_s: 1.5, read: 200, reused: 0 }
    c.measured_on = { cards: ["Card A", "Card B"], pack: "pack", release: "1", mixed: false }
    const all = c.answers.filter((x: Any) => x.column === a.column && typeof x.speed?.rate === "number").map((x: Any) => x.speed.rate).sort((x: number, y: number) => x - y), half = all.length >> 1
    c.columns[a.column].speed = all.length ? { median: all.length % 2 ? all[half] : (all[half - 1] + all[half]) / 2, low: all[0], high: all.at(-1), of: all.length } : { median: null, low: null, high: null, of: 0 }
  }
  const end = (c: Any) => { if (c.answers.every((a: Any) => ["done", "failed", "stopped"].includes(a.state))) c.state = "done" }
  return {
    all, row, setting,
    /** The next answer of the one that runs is done. */
    step() {
      const c = all.find((x) => x.state === "running"), a = c?.answers.find((x: Any) => x.state === "waiting")
      if (c && a) { Object.assign(a, { state: "done", finish: "stop", figures: { prompt_tokens: 200, tokens: 900, thinking_tokens: 500, answer_tokens: 400 }, check: c.kind === "text" ? null : { sound: true, browser: true, errors: [], notes: [] } }, answerOf(c.columns[a.column].model, a.repeat, c.kind)); if (c.order === "measured") measure(c, a); end(c); settle() }
    },
    /** Null: not its address. */
    ask(method: string, path: string, body: Any): { status: number; data: unknown } | null {
      const at = new URL(path, "http://x"), found = /^\/v1\/comparisons(?:\/([^/]+))?(?:\/([^/]+))?$/.exec(at.pathname), ok = (data: unknown) => ({ status: 200, data }), no = (status: number, message: string) => ({ status, data: { error: { message } } })
      if (!found) return null
      const [, id, action] = found
      const queue = () => ({ paused, running: all.filter((c) => ["running", "paused"].includes(c.state)).map(row)[0] ?? null, waiting: waiting().map(row), setting })
      if (id === "setting") {
        if (method === "POST" && body.limit && !setting.can_limit) return no(409, setting.why_not)
        if (method === "POST") Object.assign(setting, body)
        return ok({ ...setting })
      }
      if (id === "queue") {
        if (action === "pause" || action === "resume") { paused = action === "pause"; for (const c of all) if (c.state === (paused ? "running" : "paused")) c.state = paused ? "paused" : "running"; settle() }
        return ok(queue())
      }
      if (!id && method === "POST") { const made = body.comparisons.map(add); settle(); return ok({ comparisons: made.map(row) }) }
      if (!id) {
        const ids = at.searchParams.get("ids")?.split(","), q = at.searchParams.get("q")?.toLowerCase()
        return ok({ comparisons: ids ? ids.flatMap((x) => all.filter((c) => c.id === x)).map(row) : [...all].reverse().map(row).filter((r) => !q || String(r.title).toLowerCase().includes(q)), next: null })
      }
      const c = all.find((x) => x.id === id)
      if (!c) return no(404, "There is no such comparison.")
      if (action === "delete") { all.splice(all.indexOf(c), 1); settle(); return ok({ id, deleted: true }) }
      if (action === "stop") { for (const a of c.answers) if (a.state !== "done") a.state = "stopped"; c.state = "stopped"; settle() }
      if (action === "aliases") {
        const n = c.answers.length, column = c.columns.length
        c.columns.push({ model: body.model, effort: body.effort ?? null, display: "", avatar: "", speed: null })
        for (let r = 0; r < c.asked.repeats; r++) c.answers.push({ n: n + r, column, repeat: r + 1, speed: null, state: "waiting", text: "", figures: {}, changed: [], try: 1, check: null, earlier: [], total: null })
        if (c.state === "done" || c.state === "stopped") c.state = "queued"
        settle()
      }
      if (action === "pause" || action === "resume") {
        if (!["running", "paused"].includes(c.state)) return no(409, "This comparison does not run.")
        return this.ask("POST", `/v1/comparisons/queue/${action}`, {}) && ok(c)
      }
      return ok(c)
    },
  }
}
