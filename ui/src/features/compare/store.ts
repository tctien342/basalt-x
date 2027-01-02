// The page's side of the comparisons. The server asks the aliases and keeps everything (serve/comparisons.py): this chooses what is asked, watches the one on the page and reads the history.
import { useSyncExternalStore } from "react"

import { api, ApiError, type Api } from "@/api/client"
import { modelOf, type Model } from "@/features/chat/store"
import { words } from "@/components/ui/failure"
import { toast } from "@/components/ui/toast"
import { address, partOf, readFile, type Attachment } from "@/features/chat/attach"
import { paced } from "@/lib/paced"
import { firstPicks, FEWEST, isOver, MOST, NOTES, RETRIES, shuffled, sideAt, TIMES, type Kind, type Pick, type Run } from "./domain"
import { forget } from "./pictures"
import { after, toldOf, type Event, type Order, type Queue, type Row, type Setting, type Start, type Whole } from "./wire"

/** What the server takes with one prompt. */
export const FILES_MOST = 8
const FILES_LONG = 28_000_000, DRAW_MS = { text: 100, html: 250, svg: 250 }, PAGE = 30, KEY = "basalt.compare", VIEWS = "basalt.compare.views", VIEWS_KEPT = 50

/** `kept`: it lies with an older comparison, from where the server takes it. */
export interface Chosen extends Attachment { kept?: { from: string; file: number } }
export interface Compare {
  prompt: string; kind: Kind; picks: Pick[]; /** Answers of each alias. */ times: number; way: Order; temperature: number | null; seed: number | null; /** How often a faulty page or drawing goes back. */ retries: number
  /** What goes with a prompt of each kind, where it was changed. */ notes: Partial<Record<Kind, string>>
  /** They go with the prompt. */ files: Chosen[]; /** Files that are being read. */ reading: number
  /** It is on its way to the server. */ starting: boolean
  /** The one on the page; null while it is read, and when there is none. */ run: Run | null
  /** `away`: the server does not answer, it is asked again; `missing`: there is no such comparison. */ link: "" | "away" | "missing"
  /** null: not read yet. */ queue: Queue | null
  /** Newest first; null: not read yet. */ rows: Row[] | null; more: string | null; find: string; /** Why the history did not come. */ noRows: string
  /** null: not asked yet. */ models: Model[] | null; /** Why there is no list. */ noModels: string
  /** What an alias is, in its owner's words. */ about: Record<string, string>
}
type Choice = globalThis.Pick<Compare, "kind" | "picks" | "times" | "way" | "temperature" | "seed" | "retries" | "notes">
/** How this browser shows one: whether the names are hidden, and its columns from left to right. */
type View = globalThis.Pick<Run, "hidden" | "order"> & { /** An alias came while they were hidden: at work it shows which it is, so they are mixed once more when all is over. */ came?: boolean }

function kept<T>(key: string): Partial<T> { try { return JSON.parse(localStorage.getItem(key) ?? "{}") as Partial<T> } catch { return {} } }
const keep = (key: string, v: unknown) => { try { localStorage.setItem(key, JSON.stringify(v)) } catch { /* full or shut: it is chosen again next time */ } }
/** At temperature 0 the seed says nothing: two answers of one alias would be the same. So there is no 0 with more than one. */
const warm = (times: number, temperature: number | null) => (times > 1 && temperature === 0 ? null : temperature)
function lastChoice(): Partial<Choice> {
  const v = kept<Choice>(KEY), picks = Array.isArray(v.picks) ? v.picks.filter((p) => typeof p?.model === "string" && typeof p.effort === "string").slice(0, MOST) : []
  const num = (n: unknown) => (typeof n === "number" && Number.isFinite(n) ? n : null)
  const times = TIMES.includes(v.times!) ? v.times! : 1
  return { kind: v.kind && v.kind in NOTES ? v.kind : "text", picks, times, way: v.way === "one" || v.way === "measured" ? v.way : "all", temperature: warm(times, num(v.temperature)), seed: num(v.seed), retries: RETRIES.includes(v.retries!) ? v.retries : 2, notes: v.notes && typeof v.notes === "object" ? v.notes : {} }
}

const rest = (ms: number, signal: AbortSignal) => new Promise<void>((ok) => { const t = setTimeout(ok, ms); signal.addEventListener("abort", () => { clearTimeout(t); ok() }, { once: true }) })

export function createCompare({ client = api, random = Math.random, again = 500 }: { client?: globalThis.Pick<Api, "models" | "lora" | "comparisons">; random?(): number; /** ms until a lost connection is tried again, twice as long each time. */ again?: number } = {}) {
  const calls = client.comparisons
  let state: Compare = { prompt: "", kind: "text", picks: [], times: 1, way: "all", temperature: null, seed: null, retries: 2, notes: {}, files: [], reading: 0, starting: false, run: null, link: "", queue: null, rows: null, more: null, find: "", noRows: "", models: null, noModels: "", about: {}, ...lastChoice() }
  const listeners = new Set<() => void>(), views = new Map(Object.entries(kept<Record<string, View>>(VIEWS)) as [string, View][])
  let asks = 0, turns = 0

  const set = (p: Partial<Compare>) => { state = { ...state, ...p }; for (const f of listeners) f() }
  const choose = (p: Partial<Choice>) => {
    const next = { ...state, ...p }, temp = warm(next.times, next.temperature)
    if (temp !== next.temperature) toast(`Temperature 0 is off: with ${next.times}x all answers of an alias would be the same`)
    set({ ...p, temperature: temp })
    const { kind, picks, times, way, temperature, seed, retries, notes } = state
    keep(KEY, { kind, picks, times, way, temperature, seed, retries, notes })
  }
  function viewOf(id: string, columns: number, over: boolean): View {
    const v = views.get(id), plain = Array.from({ length: columns }, (_, i) => i), had = v?.order?.length ?? 0
    if (v && had === columns && !(v.came && over)) return v
    if (!v || had > columns) { const all = { hidden: false, order: plain }; views.set(id, all); return all }
    const order = [...v.order, ...plain.slice(had)], now = v.hidden ? { hidden: true, order: shuffled(order, random), came: !over } : { hidden: false, order }
    look(id, now)
    return now
  }
  function look(id: string, v: View) {
    views.delete(id)
    views.set(id, v)
    keep(VIEWS, Object.fromEntries([...views].filter(([, w]) => w.hidden || w.order.some((x, i) => x !== i)).slice(-VIEWS_KEPT)))
  }
  const shown = (told: Omit<Run, "hidden" | "order">): Run => { const { hidden, order } = viewOf(told.id, told.columns.length, told.sides.every((s) => isOver(s.state))); return { ...told, hidden, order } }

  /** Goes on until `signal`: a connection that is lost is made again, and begins with all there is. */
  async function follow(id: string, signal: AbortSignal) {
    let now: Omit<Run, "hidden" | "order"> | null = state.run, wait = again
    const draw = () => { if (now && !signal.aborted) set({ run: shown(now), link: "" }) }
    let drawn = paced(draw, DRAW_MS.text)
    while (!signal.aborted) {
      try {
        const stream = await calls.events(id, signal)
        try {
          for await (const { event, data } of stream.read()) {
            if (signal.aborted) return
            if (event === "gone") { set({ run: null, link: "missing" }); return }
            now = after(now, { event, data: JSON.parse(data) } as Event)
            if (event === "snapshot") { wait = again; drawn.stop(); drawn = paced(draw, DRAW_MS[now!.kind]); draw() } else drawn.ask()
          }
        } finally { stream.close() }
      } catch (e) {
        if (!signal.aborted && e instanceof ApiError && e.status === 404) { set({ run: null, link: "missing" }); return }
      }
      if (signal.aborted) return
      drawn.flush()
      set({ link: "away" })
      await rest(wait, signal)
      wait = Math.min(8000, wait * 2)
    }
  }

  async function rows(more = false) {
    const mine = ++asks, q = state.find.trim()
    try {
      // as many as are shown, so that a list that was read further does not become shorter
      const r = await calls.list({ limit: more ? PAGE : Math.max(PAGE, state.rows?.length ?? 0), ...(q ? { q } : {}), ...(more && state.more ? { before: state.more } : {}) }) as { comparisons: Row[]; next: string | null }
      if (mine !== asks) return
      set({ rows: more ? [...(state.rows ?? []), ...r.comparisons.filter((n) => !state.rows?.some((o) => o.id === n.id))] : r.comparisons, more: r.next, noRows: "" })
    } catch (e) { if (mine === asks) set({ noRows: e instanceof ApiError && e.status === 404 ? "This server keeps no comparisons yet." : words(e) }) }
  }

  /** The queue as `r` says it, or as the server says when it is asked. The history is read again when one came, went or changed its turn. */
  async function queue(r?: Promise<unknown>) {
    const turn = ++turns, was = state.queue, now = await (r ?? calls.queue()) as Queue
    if (turn !== turns) return
    const of = (q: Queue | null) => [q?.running?.id, "|", ...(q?.waiting ?? []).map((w) => w.id)].join()
    set({ queue: now })
    if (was && state.rows && of(was) !== of(now)) await rows()
  }

  /** Its aliases as they stand on the page; with hidden names as they were asked, as the order of the page would tell who is who. */
  const lined = (r: Run) => (r.hidden ? r.columns : r.order.map((i) => r.columns[i]))
  /** What was asked once, as it is asked again; its files are taken from there. */
  const same = (r: Run): Start => ({
    prompt: r.prompt, kind: r.kind, instruction: r.note, title: r.title, aliases: lined(r).map((p) => ({ model: p.model, ...(p.effort ? { effort: p.effort } : {}) })), repeats: r.times, order: r.way, ...(r.kind === "text" ? {} : { retries: r.retries }),
    ...(warm(r.times, r.temperature) === null ? {} : { temperature: r.temperature! }), ...(r.seed === null ? {} : { seed: r.seed }), ...(r.files.length ? { files: r.files.map((f) => ({ type: "kept", from: r.id, file: f.file })) } : {}),
  })
  async function send(body: Start): Promise<Whole | null> {
    if (state.starting) return null
    set({ starting: true })
    try {
      const whole = await calls.start(body) as Whole
      if (state.run?.hidden) look(whole.id, { hidden: true, order: shuffled(whole.columns.map((_, i) => i), random) })
      return whole
    } finally { set({ starting: false }); void queue().catch(() => { /* it is read again soon */ }) }
  }
  const showNow = (w: Whole | null) => { if (w) set({ run: shown(toldOf(w)), link: "" }); return w?.id ?? null }
  const form = (): Start => {
    const { prompt, kind, picks, times, way, temperature, seed, retries, notes, files } = state
    return {
      prompt: prompt.trim(), kind, instruction: (notes[kind] ?? NOTES[kind]).trim(), aliases: picks.map((p) => ({ model: p.model, ...(p.effort ? { effort: p.effort } : {}) })), repeats: times, order: way, ...(kind === "text" ? {} : { retries }),
      ...(temperature === null ? {} : { temperature }), ...(seed === null ? {} : { seed }), ...(files.length ? { files: files.map((f) => (f.kept ? { type: "kept", ...f.kept } : partOf(f))) } : {}),
    }
  }
  const whole = () => !!state.prompt.trim() && state.picks.length >= FEWEST && !state.reading

  /** The files of one, read so that they can be shown. */
  const filesOf = (r: globalThis.Pick<Run, "id" | "files">): Promise<Chosen[]> => Promise.all(r.files.map(async (f) => ({ name: f.name, type: f.type, size: f.size, url: await address(new Blob([await calls.file(r.id, f.file)], { type: f.type })), kept: { from: r.id, file: f.file } })))

  async function loadModels() {
    try {
      const r = await client.models(), models = (r.data ?? r.models ?? []).filter((m) => typeof m?.id === "string").map(modelOf)
      const picks = state.picks.filter((p) => models.some((m) => m.id === p.model))
      set({ models, noModels: "", picks: picks.length >= FEWEST ? picks : [...picks, ...firstPicks(models.filter((m) => !picks.some((p) => p.model === m.id)))].slice(0, FEWEST) })
      if (models.length === 1 && state.picks.length < FEWEST) set({ picks: firstPicks(models) })
    } catch (e) { set({ noModels: words(e), models: state.models ?? [] }) }
    void client.lora.aliases().then((r) => set({ about: Object.fromEntries((r.aliases ?? []).map((a) => [String(a.name), String(a.about || a.purpose || a.display || "")])) }), () => { /* the names are enough */ })
  }

  /** The answers of a column, or one of them. */
  const mine = (run: Run, place: number, round?: number) => (round === undefined ? Array.from({ length: run.times }, (_, r) => r) : [round]).map((r) => run.sides[sideAt(run, place, r)])
  const answers = async (verb: "stop" | "again", place: number, round?: number) => {
    const run = state.run
    if (!run) return
    for (const s of mine(run, place, round)) if (isOver(s.state) === (verb === "again")) await calls.answer(run.id, s.n, verb)
  }

  return {
    get: () => state,
    subscribe(f: () => void) { listeners.add(f); return () => { listeners.delete(f) } },
    /** The aliases, each time the page is opened. */
    open: loadModels,
    choose,
    write(prompt: string) { set({ prompt }) },
    pick(at: number, p: Partial<Pick>) { choose({ picks: state.picks.map((x, i) => (i === at ? { ...x, ...p } : x)) }) },
    add(model: string) { if (state.picks.length < MOST) choose({ picks: [...state.picks, { model, effort: "" }] }) },
    /** The picks in another order: `order` has their places until now. */
    line(order: readonly number[]) { choose({ picks: order.map((i) => state.picks[i]) }) },
    drop(at: number) { if (state.picks.length > FEWEST) choose({ picks: state.picks.filter((_, i) => i !== at) }) },
    async attach(list: File[]) {
      const take = list.slice(0, Math.max(0, FILES_MOST - state.files.length - state.reading))
      if (list.length > take.length) toast(`One prompt takes ${FILES_MOST} files`, { tone: "err" })
      set({ reading: state.reading + take.length })
      for (const file of take) {
        try {
          const a = await readFile(file)
          if (state.files.reduce((n, f) => n + (f.kept ? 0 : f.url.length), a.url.length) > FILES_LONG) throw new Error("the files together would be too large")
          set({ files: [...state.files, a] })
        } catch (e) { toast(`${file.name || "The file"} was not attached: ${(e as Error).message}.`, { tone: "err" }) }
        set({ reading: state.reading - 1 })
      }
    },
    detach(at: number) { set({ files: state.files.filter((_, i) => i !== at) }) },
    filesOf,
    /** Hands the form to the server, puts it on the page and gives its id; throws what the server says against it. When the names of the one on the page are hidden, these are too. */
    start: async (): Promise<string | null> => (whole() ? showNow(await send(form())) : null),
    /** The same, but the page stays as it is. Gives its place in the queue, 0 when it began at once. */
    async enqueue(): Promise<number | null> { const w = whole() ? await send(form()) : null; return w && (w.place ?? 0) },
    /** The one on the page once more, as a new one. */
    repeat: async (): Promise<string | null> => (state.run ? showNow(await send(same(state.run))) : null),
    /** More aliases for the one on the page, one call each. Its answers stay; the new ones come with its events. Throws why not. */
    async extend(picks: readonly Pick[]) {
      const id = state.run?.id
      if (!id) return
      try { for (const { model, effort } of picks) await calls.extend(id, { model, ...(effort ? { effort } : {}) }) }
      finally { void Promise.all([queue(), rows()]).catch(() => { /* they are read again soon */ }) }
    },
    /** The aliases that the form has more than `run`, when nothing else in it is changed but their order. */
    extra(run: Run): readonly Pick[] {
      const { title: _, aliases: __, ...asked } = same(run), { aliases: ___, ...now } = form(), more = [...state.picks]
      for (const c of run.columns) { const at = more.findIndex((p) => p.model === c.model && p.effort === c.effort); if (at < 0) return []; more.splice(at, 1) }
      return !state.reading && JSON.stringify(asked) === JSON.stringify(now) ? more : []
    },
    /** What runs and what waits; with `verb` it is paused, goes on, or lets the next one go first. */
    queue: (verb?: "pause" | "resume" | "skip") => queue(verb && calls.queue(verb)),
    move: (id: string, to: "first" | "up" | "down") => queue(calls.move(id, to)),
    /** Follows one until the function it gives is called; "" for none. */
    watch(id: string): () => void {
      const ctl = new AbortController()
      if (state.run?.id !== id || state.link) set({ run: state.run?.id === id ? state.run : null, link: "" })
      if (id) void follow(id, ctl.signal)
      return () => ctl.abort()
    },
    /** One answer once more, or without `round` those of a column that are over; the others stay. */
    again: (place: number, round?: number) => answers("again", place, round),
    /** One try more for an answer that is over, from the file that is there. `said`: what is wrong with it. Throws why not. */
    async mend(place: number, round: number, said: string) { const run = state.run; if (run) await calls.answer(run.id, mine(run, place, round)[0].n, "mend", { said }) },
    /** Ends one answer, or without `round` a whole column; what it wrote stays. */
    stop: (place: number, round?: number) => answers("stop", place, round),
    /** For the whole one. What comes of it is told by its events. */
    async act(id: string, verb: "pause" | "resume" | "stop") { await calls.act(id, verb); await queue() },
    /** Changes the setting for all comparisons; what is left out stays. An answer about the queue that is still on its way knows nothing of it. */
    async setting(change: Partial<globalThis.Pick<Setting, "when_busy" | "limit">>) { const setting = await calls.setting(change) as Setting; turns++; if (state.queue) set({ queue: { ...state.queue, setting } }) },
    async rename(id: string, title: string) { await calls.set(id, { title }); await rows() },
    async remove(id: string) {
      await calls.remove(id)
      void forget(id)
      if (views.delete(id)) keep(VIEWS, Object.fromEntries(views))
      set({ rows: state.rows?.filter((r) => r.id !== id) ?? null, ...(state.run?.id === id ? { run: null, link: "missing" as const } : {}) })
      await Promise.all([rows(), queue()])
    },
    /** The history from its beginning, as far as it was read, or its next part. */
    rows,
    find(find: string) { set({ find }); return rows() },
    /** A part of the history for somebody else than the list on the page, which stays as it is. */
    past: (find: string, before?: string) => calls.list({ limit: PAGE, ...(find.trim() ? { q: find.trim() } : {}), ...(before ? { before } : {}) }) as Promise<{ comparisons: Row[]; next: string | null }>,
    /** One of it, as this browser shows it; the one on the page stays. */
    read: async (id: string): Promise<Run> => shown(toldOf(await calls.one(id) as Whole)),
    /** What was asked, with all its settings, in the form again. */
    reuse(run: Run) {
      const known = state.models ?? [], picks = lined(run).map(({ model, effort }) => ({ model, effort })).filter((p) => !known.length || known.some((m) => m.id === p.model))
      choose({ kind: run.kind, times: run.times, way: run.way, temperature: run.temperature, seed: run.seed, ...(run.kind === "text" ? {} : { retries: run.retries }), notes: { ...state.notes, [run.kind]: run.note }, ...(picks.length >= FEWEST ? { picks } : {}) })
      set({ prompt: run.prompt, files: [] })
      if (run.files.length) void filesOf(run).then((files) => set({ files: [...files, ...state.files] }), () => toast("The files of this comparison did not come", { tone: "err" }))
    },
    /** Whether the names of one are hidden here. */
    hides: (id: string): boolean => views.get(id)?.hidden ?? false,
    /** The columns of one from left to right, as this browser shows them; those of hidden names as they were asked. */
    orderOf(id: string, columns: number): number[] {
      const v = views.get(id), plain = Array.from({ length: columns }, (_, i) => i)
      return v && !v.hidden && v.order.length <= columns ? [...v.order, ...plain.slice(v.order.length)] : plain
    },
    /** The columns of the one on the page in another order, kept in this browser like the mixed one. */
    arrange(order: readonly number[]) {
      const run = state.run
      if (!run || order.length !== run.order.length) return
      look(run.id, { ...views.get(run.id), hidden: run.hidden, order: [...order] })
      set({ run: shown(run) })
    },
    /** Hides the names and mixes the columns, or says who is who; the columns stay where they are then. */
    hide(hidden: boolean) {
      const run = state.run
      if (!run) return
      look(run.id, { hidden, order: hidden ? shuffled(run.order, random) : run.order })
      set({ run: shown(run) })
    },
  }
}

export const compare = createCompare()
export function useCompare<T>(read: (s: Compare) => T): T {
  return useSyncExternalStore(compare.subscribe, () => read(compare.get()), () => read(compare.get()))
}
