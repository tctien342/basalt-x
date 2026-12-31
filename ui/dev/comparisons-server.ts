/** The server's queue of comparisons, made up, as far as the agent's tools ask it (serve/comparisons.py): one runs at a time, and `step` ends one answer of it. */
type Any = Record<string, any>
export function comparisonsServer(answerOf: (model: string, repeat: number, kind: string) => Any = (model, repeat) => ({ text: `${model} says ${repeat}` })) {
  const all: Any[] = []
  let paused = false, nth = 0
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
  const row = (c: Any): Any => ({ ...Object.fromEntries(["id", "title", "kind", "state", "why", "place", "at", "by", "when_busy"].map((k) => [k, c[k]])), repeats: c.asked.repeats, files: c.asked.files?.length ?? 0, prompt: c.asked.prompt.slice(0, 300),
    columns: c.columns, counts: counts(c), error: c.answers.find((a: Any) => a.error)?.error ?? null, retries: c.asked.retries ?? 2, checked: checked(c) })
  const add = ({ by, ...asked }: Any) => {
    const c: Any = { id: `c${String(++nth).padStart(11, "0")}`, title: asked.title ?? asked.prompt.split("\n")[0], kind: asked.kind, state: "queued", at: 1798650000 + nth * 60, by, when_busy: asked.when_busy, asked,
      columns: asked.aliases.map((a: Any) => ({ model: a.model, effort: a.effort ?? null, display: "", avatar: "" })),
      answers: Array.from({ length: asked.repeats * asked.aliases.length }, (_, n) => ({ n, column: n % asked.aliases.length, repeat: Math.floor(n / asked.aliases.length) + 1, state: "waiting", text: "", figures: {}, changed: [], try: 1, check: null, earlier: [], total: null })) }
    all.push(c)
    return c
  }
  const end = (c: Any) => { if (c.answers.every((a: Any) => ["done", "failed", "stopped"].includes(a.state))) c.state = "done" }
  return {
    all, row,
    /** The next answer of the one that runs is done. */
    step() {
      const c = all.find((x) => x.state === "running"), a = c?.answers.find((x: Any) => x.state === "waiting")
      if (c && a) { Object.assign(a, { state: "done", finish: "stop", figures: { prompt_tokens: 200, tokens: 900, thinking_tokens: 500, answer_tokens: 400 }, check: c.kind === "text" ? null : { sound: true, browser: true, errors: [], notes: [] } }, answerOf(c.columns[a.column].model, a.repeat, c.kind)); end(c); settle() }
    },
    /** Null: not its address. */
    ask(method: string, path: string, body: Any): { status: number; data: unknown } | null {
      const at = new URL(path, "http://x"), found = /^\/v1\/comparisons(?:\/([^/]+))?(?:\/([^/]+))?$/.exec(at.pathname), ok = (data: unknown) => ({ status: 200, data }), no = (status: number, message: string) => ({ status, data: { error: { message } } })
      if (!found) return null
      const [, id, action] = found
      const queue = () => ({ paused, running: all.filter((c) => ["running", "paused"].includes(c.state)).map(row)[0] ?? null, waiting: waiting().map(row) })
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
      if (action === "pause" || action === "resume") {
        if (!["running", "paused"].includes(c.state)) return no(409, "This comparison does not run.")
        return this.ask("POST", `/v1/comparisons/queue/${action}`, {}) && ok(c)
      }
      return ok(c)
    },
  }
}
