// The runs. Outside React, so that a run goes on while another page is open. One run at a time is at work; its columns ask the engine side by side or one after another.
import { useSyncExternalStore } from "react"

import { api, type Api } from "@/api/client"
import { chatStatus } from "@/features/chat/status"
import { modelOf, type Model } from "@/features/chat/store"
import { paced } from "@/lib/paced"
import { asked, firstPicks, FEWEST, isOver, MOST, NOTES, shuffled, sideAt, TIMES, timesOf, type Kind, type Pick, type Run, type Side } from "./domain"
import { browserKept, KEEP, type Kept } from "./kept"

/**
 * A browser keeps six connections to a server. One is the engine's state stream, one has to stay free for everything else the page reads, and a chat at work has one:
 * so many columns are asked at once, the others wait here.
 */
const LINES = 4
const DRAW_MS = 60, KEY = "basalt.compare"

export interface Compare {
  prompt: string; kind: Kind; picks: Pick[]; /** Answers of each alias. */ times: number; oneByOne: boolean; temperature: number | null; seed: number | null
  /** What goes with a prompt of each kind, where it was changed. */ notes: Partial<Record<Kind, string>>
  /** Newest first. */ runs: Run[]
  /** The run on the page; "" for none. */ shown: string
  /** The run at work; "" for none. */ busy: string
  /** null: not asked yet. */ models: Model[] | null; /** Why there is no list. */ noModels: string
  /** What an alias is, in its owner's words. */ about: Record<string, string>
  /** The browser would not keep the runs. */ unkept: boolean
}
type Choice = globalThis.Pick<Compare, "kind" | "picks" | "times" | "oneByOne" | "temperature" | "seed" | "notes">

function lastChoice(): Partial<Choice> {
  try {
    const v = JSON.parse(localStorage.getItem(KEY) ?? "{}") as Partial<Choice>
    const picks = Array.isArray(v.picks) ? v.picks.filter((p) => typeof p?.model === "string" && typeof p.effort === "string").slice(0, MOST) : []
    const num = (n: unknown) => (typeof n === "number" && Number.isFinite(n) ? n : null)
    return { kind: v.kind && v.kind in NOTES ? v.kind : "text", picks, times: TIMES.includes(v.times!) ? v.times : 1, oneByOne: v.oneByOne === true, temperature: num(v.temperature), seed: num(v.seed), notes: v.notes && typeof v.notes === "object" ? v.notes : {} }
  } catch { return {} }
}

const words = (e: unknown): string => (e instanceof TypeError ? "The connection to the engine was lost." : e instanceof Error ? e.message : String(e))

interface Chunk {
  error?: { message?: string } | string; usage?: { completion_tokens?: number; completion_tokens_details?: { reasoning_tokens?: number } } | null; timings?: { predicted_per_second?: number } | null
  prompt_progress?: { total?: number; processed?: number }; choices?: { finish_reason?: string | null; delta?: { content?: string | null; reasoning_content?: string | null; reasoning?: string | null } }[]
}

export function createCompare({ client = api, kept = browserKept, chatting = () => chatStatus.get().working, random = Math.random }: { client?: globalThis.Pick<Api, "chat" | "models" | "lora">; kept?: Kept; chatting?(): boolean; random?(): number } = {}) {
  let state: Compare = { prompt: "", kind: "text", picks: [], times: 1, oneByOne: false, temperature: null, seed: null, notes: {}, runs: [], shown: "", busy: "", models: null, noModels: "", about: {}, unkept: false, ...lastChoice() }
  const listeners = new Set<() => void>(), jobs = new Map<number, AbortController>(), queue: number[] = []
  let opened: Promise<void> | null = null

  const set = (p: Partial<Compare>) => { state = { ...state, ...p }; for (const f of listeners) f() }
  const choose = (p: Partial<Choice>) => {
    set(p)
    const { kind, picks, times, oneByOne, temperature, seed, notes } = state
    try { localStorage.setItem(KEY, JSON.stringify({ kind, picks, times, oneByOne, temperature, seed, notes })) } catch { /* full or shut: it is chosen again next time */ }
  }
  const find = (id: string) => state.runs.find((r) => r.id === id)
  const change = (id: string, f: (r: Run) => Run) => set({ runs: state.runs.map((r) => (r.id === id ? f(r) : r)) })
  const side = (id: string, at: number, p: Partial<Side>) => change(id, (r) => ({ ...r, sides: r.sides.map((s, i) => (i === at ? { ...s, ...p } : s)) }))

  // one write after another, so that an older state never comes last
  let writing: Promise<unknown> = Promise.resolve()
  const keep = (act: () => Promise<void>) => { writing = writing.then(act).then(() => { if (state.unkept) set({ unkept: false }) }, () => { if (!state.unkept) set({ unkept: true }) }) }
  const save = (id: string) => keep(async () => { const run = find(id); if (run) await kept.put(run) })

  /** Columns that write are drawn together, at a pace. */
  const news = new Map<number, Partial<Side>>()
  const drawn = paced(() => {
    if (!news.size) return
    const now = new Map(news)
    news.clear()
    change(state.busy, (r) => ({ ...r, sides: r.sides.map((s, i) => (now.has(i) ? { ...s, ...now.get(i) } : s)) }))
  }, DRAW_MS)

  async function ask(id: string, at: number, ctl: AbortController) {
    const run = find(id)!, { model, effort } = run.sides[at], began = Date.now(), since = () => (Date.now() - began) / 1000
    const now: globalThis.Pick<Side, "state" | "text" | "thinking" | "figures" | "read"> = { state: "waits", text: "", thinking: "", figures: {} }
    const put = () => { news.set(at, { ...now }); drawn.ask() }
    let finish = "", end: Partial<Side> = { state: "done" }
    side(id, at, { state: "waits", asked: began })
    try {
      const stream = await client.chat.stream({
        // no notes, tools or knowledge of the alias: they would read what the owner saved, and could write to it. Its instructions, adapters, template and settings stay
        model, messages: [{ role: "user", content: asked(run) }], tool_choice: "none", stream_options: { include_usage: true }, return_progress: true,
        ...(effort ? { reasoning_effort: effort } : {}), ...(run.temperature !== null ? { temperature: run.temperature } : {}), ...(run.seed !== null ? { seed: run.seed + Math.floor(at / run.order.length) } : {}),
      }, ctl.signal)
      try {
        for await (const event of stream.read()) {
          let c: Chunk
          try { c = JSON.parse(event.data) as Chunk } catch { continue }
          if (c.error) throw new Error((typeof c.error === "string" ? c.error : c.error.message) || "The engine reported an error while writing.")
          const u = c.usage, choice = c.choices?.[0], delta = choice?.delta, thought = delta?.reasoning_content ?? delta?.reasoning ?? "", said = delta?.content ?? ""
          if (u) now.figures = { ...now.figures, tokens: u.completion_tokens, thought: u.completion_tokens_details?.reasoning_tokens }
          if (c.timings?.predicted_per_second) now.figures = { ...now.figures, speed: c.timings.predicted_per_second }
          if (c.prompt_progress && !thought && !said && (now.state === "waits" || now.state === "reads")) { now.state = "reads"; now.read = c.prompt_progress.total ? (c.prompt_progress.processed ?? 0) / c.prompt_progress.total : undefined }
          if (thought) { now.thinking += thought; if (!now.text) now.state = "thinks" }
          if (said) {
            now.text += said
            if (now.text.trim()) { now.state = "writes"; if (now.figures.first === undefined) now.figures = { ...now.figures, first: since() } }
          }
          if (choice?.finish_reason) finish = choice.finish_reason
          put()
        }
      } finally { stream.close() }
      if (!finish) throw new TypeError("closed")
      if (!now.text.trim()) end = { state: "failed", why: finish === "length" ? "It reached its token limit before it answered." : "It ended without an answer." }
      else if (finish === "length") end.why = "Cut off at its token limit."
    } catch (e) {
      end = ctl.signal.aborted ? { state: "stopped" } : { state: "failed", why: words(e) }
    }
    drawn.flush()
    news.delete(at)
    side(id, at, { ...now, read: undefined, ...end, figures: { ...now.figures, time: since() } })
  }

  /** Starts what may start now. */
  function next() {
    const id = state.busy, run = find(id)
    if (!run) return
    const most = run.oneByOne ? 1 : LINES - (chatting() ? 1 : 0)
    while (jobs.size < most && queue.length) {
      const at = queue.shift()!, ctl = new AbortController()
      jobs.set(at, ctl)
      void ask(id, at, ctl).finally(() => {
        jobs.delete(at)
        if (!jobs.size && !queue.length) set({ busy: "" })
        save(id)
        next()
      })
    }
  }
  const FRESH = { state: "queued", text: "", thinking: "", figures: {}, why: undefined, read: undefined, asked: undefined } as const

  const rounds = (run: Run, place: number, round?: number) => (round === undefined ? Array.from({ length: timesOf(run) }, (_, r) => sideAt(run, place, r)) : [sideAt(run, place, round)])

  /** The oldest go when there are too many; never the one at work. */
  function trim() {
    const gone = state.runs.slice(KEEP).filter((r) => r.id !== state.busy)
    if (!gone.length) return
    set({ runs: state.runs.filter((r) => !gone.includes(r)) })
    for (const r of gone) keep(() => kept.remove(r.id))
  }

  async function open() {
    const load = kept.list().then((rows) => {
      const old = rows.filter((r) => r?.id && !find(r.id)).map((r) => ({ ...r, sides: r.sides.map((s) => (isOver(s.state) ? s : { ...s, state: "stopped" as const, why: "The page was closed before it was finished." })) }))
      set({ runs: [...state.runs, ...old].sort((a, b) => b.at - a.at) })
      trim()
    }, () => set({ unkept: true }))
    await Promise.all([load, loadModels()])
  }
  async function loadModels() {
    try {
      const r = await client.models(), models = (r.data ?? r.models ?? []).filter((m) => typeof m?.id === "string").map(modelOf)
      const picks = state.picks.filter((p) => models.some((m) => m.id === p.model))
      set({ models, noModels: "", picks: picks.length >= FEWEST ? picks : [...picks, ...firstPicks(models.filter((m) => !picks.some((p) => p.model === m.id)))].slice(0, FEWEST) })
      if (models.length === 1 && state.picks.length < FEWEST) set({ picks: firstPicks(models) })
    } catch (e) { set({ noModels: words(e), models: state.models ?? [] }) }
    void client.lora.aliases().then((r) => set({ about: Object.fromEntries((r.aliases ?? []).map((a) => [String(a.name), String(a.about || a.purpose || a.display || "")])) }), () => { /* the names are enough */ })
  }

  return {
    get: () => state,
    subscribe(f: () => void) { listeners.add(f); return () => { listeners.delete(f) } },
    /** The kept runs and the models, once; the models again each time the page is opened. */
    open() { if (opened) void loadModels(); else opened = open(); return opened! },
    choose,
    write(prompt: string) { set({ prompt }) },
    pick(at: number, p: Partial<Pick>) { choose({ picks: state.picks.map((x, i) => (i === at ? { ...x, ...p } : x)) }) },
    add(model: string) { if (state.picks.length < MOST) choose({ picks: [...state.picks, { model, effort: "" }] }) },
    drop(at: number) { if (state.picks.length > FEWEST) choose({ picks: state.picks.filter((_, i) => i !== at) }) },
    /** `model`: the one that is served now. When the names of the run before were hidden, these are too. */
    run(model?: string): boolean {
      const { prompt, kind, picks, times, oneByOne, temperature, seed, notes } = state
      if (state.busy || !prompt.trim() || picks.length < FEWEST) return false
      const id = `r-${Date.now().toString(36)}-${Math.floor(Math.random() * 1e6).toString(36)}`, hidden = find(state.shown)?.hidden ?? false, places = picks.map((_, i) => i)
      const run: Run = { id, model, at: Date.now() / 1000, kind, prompt: prompt.trim(), note: (notes[kind] ?? NOTES[kind]).trim(), oneByOne, temperature, seed, hidden, order: hidden ? shuffled(places, random) : places, sides: Array.from({ length: times }, () => picks.map((p) => ({ ...p, ...FRESH, go: 0 }))).flat() }
      set({ runs: [run, ...state.runs], shown: id, busy: id })
      queue.push(...run.sides.keys())
      trim()
      save(id)
      next()
      return true
    },
    /** One answer once more, or without `round` all of a column; the others stay. */
    again(id: string, place: number, round?: number) {
      const run = find(id)
      if (!run || (state.busy && state.busy !== id)) return
      const free = rounds(run, place, round).filter((at) => run.sides[at] && !jobs.has(at) && !queue.includes(at))
      if (!free.length) return
      for (const at of free) side(id, at, { ...FRESH, go: run.sides[at].go + 1 })
      queue.push(...free)
      set({ busy: id })
      next()
    },
    /** One answer or a column of the run at work, or all of it. */
    stop(place?: number, round?: number) {
      const id = state.busy, run = find(id), mine = run && place !== undefined ? rounds(run, place, round) : null, all = queue.filter((q) => !mine || mine.includes(q))
      if (!id) return
      for (const q of all) { queue.splice(queue.indexOf(q), 1); side(id, q, { state: "stopped" }) }
      for (const [k, ctl] of jobs) if (!mine || mine.includes(k)) ctl.abort()
      if (!jobs.size && !queue.length) { set({ busy: "" }); save(id) }
    },
    show(id: string) { set({ shown: id }) },
    /** The prompt of a run and all that was chosen with it, in the field again. */
    reuse(id: string) {
      const run = find(id)
      if (!run) return
      const known = state.models ?? [], picks = run.sides.slice(0, run.order.length).map(({ model, effort }) => ({ model, effort })).filter((p) => !known.length || known.some((m) => m.id === p.model))
      choose({ kind: run.kind, times: timesOf(run), oneByOne: run.oneByOne, temperature: run.temperature, seed: run.seed, notes: { ...state.notes, [run.kind]: run.note }, ...(picks.length >= FEWEST ? { picks } : {}) })
      set({ prompt: run.prompt, shown: "" })
    },
    /** Gives a way back. */
    remove(id: string): (() => void) | null {
      const run = find(id)
      if (!run || state.busy === id) return null
      set({ runs: state.runs.filter((r) => r.id !== id), shown: state.shown === id ? "" : state.shown })
      keep(() => kept.remove(id))
      return () => { if (find(id)) return; set({ runs: [...state.runs, run].sort((a, b) => b.at - a.at) }); save(id) }
    },
    /** Hides the names and mixes the columns, or says who is who; the columns stay where they are then. */
    hide(id: string, hidden: boolean) {
      change(id, (r) => ({ ...r, hidden, ...(hidden ? { order: shuffled(r.order, random) } : {}) }))
      if (state.busy !== id) save(id)
    },
  }
}

export const compare = createCompare()
export function useCompare<T>(read: (s: Compare) => T): T {
  return useSyncExternalStore(compare.subscribe, () => read(compare.get()), () => read(compare.get()))
}
