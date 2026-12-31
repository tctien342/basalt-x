// The grounds that a model wrote for the reader (serve/grounds): the list as the server has it, asked for while somebody looks at it, and what this page sees of a new one. No React.
import { api, type Api } from "@/api/client"
import { demo, type Fault } from "./ground"
import { paintCode, Unpainted, type Painted } from "./run"
import type { Spec } from "./ground"

export type State = "waiting" | "writing" | "checking" | "mending" | "done" | "failed" | "stopped"
export interface Row { id: string; name: string; prompt: string; /** Its own choice; null: the one for all. */ alias: string | null; /** Who writes it now. */ writer: string; /** The alias that should but is gone; then `writer` stands in. */ missing: string | null; state: State; why: string | null; error: string | null; wish: string; written: number; thought: number; mended: number; /** Mendings a wish may take. */ tries: number; version: number | null; look: boolean; at: number; changed: number }
/** What holds for all that say nothing else: who writes (`alias` null: the base model; `writer`: who does it now; `gone`: the chosen one is not there any more), and how many mendings a wish may take. */
export interface Setting { alias: string | null; writer: string; gone: boolean; tries: number }
export interface Version { number: number; by: "model" | "hand" | "back"; alias: string | null; asked: string; at: number; sound: boolean | null; faults: Fault[]; seen: boolean }
export interface Whole extends Row { code: string | null; text: string; versions: Version[] }
export interface Owns { /** Null until the server has said. */ rows: Row[] | null; setting: Setting | null; /** This server has none of it. */ absent: boolean; fault: string; /** Those that were opened or drawn, as they were then. */ wholes: Record<string, Whole> }

/** Something of it is still to come. */
export const moves = (r: Pick<Row, "state">): boolean => r.state === "waiting" || r.state === "writing" || r.state === "checking" || r.state === "mending"
/** How it goes, in few words. */
export function saidOf(r: Row): string {
  if (r.state === "writing" || r.state === "mending" || r.state === "waiting") {
    if (r.why) return { queue: "Waits for another one", engine: "The engine takes no requests now", hand: "Paused with the comparisons", request: "Gives way to a request", limit: "Rests, for the limit" }[r.why] ?? "Waits"
    if (r.state === "waiting") return "Waits"
    if (r.state === "mending") return `Mending, ${Math.max(1, r.mended)} of ${r.tries}`
    return r.written ? "Writes" : r.thought ? "Thinks" : "Begins"
  }
  return { checking: "Is checked", done: "", failed: r.why === "faulty" ? "Still has a fault" : r.version ? "The change failed" : "Failed", stopped: "Stopped" }[r.state]
}

export function createOwn({ client = api, paint = paintCode, every = { moving: 1000, still: 8000 } }: { client?: Pick<Api, "grounds">; paint?: (code: string, spec: Spec, signal: AbortSignal) => Promise<Painted>; /** ms between two looks at the list. */ every?: { moving: number; still: number } } = {}) {
  const calls = client.grounds, listeners = new Set<() => void>(), looked = new Set<string>()
  let state: Owns = { rows: null, setting: null, absent: false, fault: "", wholes: {} }, seq: unknown = null, watchers = 0, timer: ReturnType<typeof setTimeout> | undefined, opened = "", asking = false, again = false
  const set = (p: Partial<Owns>) => { state = { ...state, ...p }; for (const f of listeners) f() }
  const keep = (w: Whole) => { set({ wholes: { ...state.wholes, [w.id]: w }, rows: state.rows?.some((r) => r.id === w.id) ? state.rows.map((r) => (r.id === w.id ? w : r)) : [w, ...state.rows ?? []] }); return w }

  /** Draws a new version as it will be used, in both shapes, and tells the server what is wrong with it. */
  async function see(row: Row) {
    const key = `${row.id} ${row.version}`
    if (looked.has(key)) return
    looked.add(key)
    try {
      const { code, version } = await whole(row.id)
      if (!code || version !== row.version) return
      const wide = demo(1, 1), faults: Fault[] = []
      for (const spec of [wide, { ...wide, w: 1200, h: 1500, title: { x: 60, y: 60, w: 900, h: 200 }, foot: [{ x: 60, y: 1420, w: 120, h: 16 }, { x: 890, y: 1420, w: 250, h: 16 }], cards: wide.cards.map((c, i) => ({ ...c, x: 60 + (i % 2) * 555, y: 320 + (i >> 1) * 540, w: 525, h: 500 })) }]) {
        try { const p = await paint(code, spec, new AbortController().signal); p.picture.close(); faults.push(...p.faults) } catch (e) { if (!(e instanceof Unpainted)) throw e; faults.push(...e.faults) }
        if (faults.length) break
      }
      keep(await calls.act(row.id, "seen", { version: row.version, faults: faults.slice(0, 10) }) as Whole)
    } catch { looked.delete(key) }          // the next reading tries again
  }
  async function whole(id: string): Promise<Whole> { return keep(await calls.get(id) as Whole) }

  async function read() {
    clearTimeout(timer)
    if (asking) { again = true; return }
    asking = true
    try {
      const told = await calls.list() as { grounds: Row[]; seq: unknown } & { setting: Setting }, changed = told.seq !== seq || !state.rows
      seq = told.seq
      if (changed || state.fault) set({ rows: told.grounds, setting: told.setting, fault: "", absent: false })
      const row = told.grounds.find((r) => r.id === opened), had = state.wholes[opened]
      if (row && (!had || had.changed !== row.changed || moves(row))) await whole(row.id)
      for (const r of told.grounds) if (r.look) void see(r)
    } catch (e) { if ((e as { status?: number }).status === 404) set({ absent: true }); else set({ fault: e instanceof Error ? e.message : String(e) }) }
    asking = false
    if (!watchers || state.absent) return
    timer = setTimeout(() => void read(), again ? 0 : state.rows?.some(moves) ? every.moving : every.still)
    again = false
  }
  const did = async (what: Promise<unknown>) => { const w = keep(await what as Whole); void read(); return w }
  return {
    get: () => state,
    subscribe(f: () => void) { listeners.add(f); return () => { listeners.delete(f) } },
    /** The list is kept up to date until the answer is called. */
    watch() { if (!watchers++) void read(); return () => { if (!--watchers) clearTimeout(timer) } },
    /** The one that is looked at closely: its text comes while it is written. */
    open(id: string) { opened = id; if (id) void whole(id).catch(() => { /* the list says why */ }) },
    whole,
    version: async (id: string, n: number) => (await calls.version(id, n) as { code: string }).code,
    write: (prompt: string, alias: string | null, name: string, tries?: number) => did(calls.write({ prompt, alias, ...(name ? { name } : {}), ...(tries === undefined ? {} : { tries }) })),
    change: (id: string, prompt: string, code?: string) => did(calls.act(id, "change", { prompt, ...(code === undefined ? {} : { code }) })),
    save: (id: string, what: { code?: string; name?: string; alias?: string | null; tries?: number }) => did(calls.act(id, "save", what)),
    /** On from where the tries were used up. */
    mend: (id: string) => did(calls.act(id, "mend")),
    back: (id: string, version: number) => did(calls.act(id, "back", { version })),
    stop: (id: string) => did(calls.act(id, "stop")),
    /** What holds for all from now on; the alias is the same choice as on the Engine page. */
    async setAll(what: { alias?: string | null; tries?: number }) { set({ setting: await calls.setting(what) as Setting }); void read() },
    async remove(id: string) { await calls.act(id, "delete"); const { [id]: _, ...wholes } = state.wholes; set({ wholes, rows: state.rows?.filter((r) => r.id !== id) ?? null }) },
  }
}
export const own = createOwn()
