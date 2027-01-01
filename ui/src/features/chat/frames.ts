// Frames with pages that a model wrote, watched together. A script that never ends takes its frame's process with it, and browsers put all frames of this kind into one: so only
// one of them at a time gets something new to run, every frame is asked now and then whether it is alive, and when some are not, all of these are taken away. The one whose turn
// it was is to blame and stays away; the others begin again. Where a browser runs frames in the process of the page itself (Firefox, Safari) nobody can ask: there only the browser's own warning helps.

/** Asked so often, and given up after so long without an answer. */
export const BEAT = 1000, DEAD = 4000

export interface Watched { /** Asks the frame; its answer goes to `heard`. */ ask(): void; /** The frame is to go at once. `blamed`: for good, else it may begin again by itself after `AGAIN`. */ down(blamed: boolean): void }
export const AGAIN = 1500
interface Row { it: Watched; asked: number; strikes: number }

/** One that is still written and wants to be drawn as far as it is. */
export interface Grows { /** Nothing of it is to be seen yet. */ first: boolean; /** Its place on the screen. */ el: Element }
interface Turn { row: object; go(free: (drew?: boolean) => void): void; grows?: Grows }
/** The rest of the page between two drawings of what grows, ms: before one that shows nothing yet, before any other; and at least so many times as long as the last drawing took, up to `most`. While one is run by hand all of it goes slower. */
const GAP = { first: 300, next: 1100, most: 6000 }, TIMES = 4, SLOWER = 2.5

/**
 * The one line for all that runs or draws in a frame, one at a time. What is run by hand and the final picture of a finished one go first, in their order and without a rest.
 * What grows shares what is left: one is drawn, the page rests, then the next. So two and eighteen cost the same, each of eighteen is only renewed more seldom.
 * Next is one never drawn, from the top of the screen; then the one drawn longest ago, and every other time the one that is pointed at or has the focus.
 */
export function createLine(clock: { now(): number; after(f: () => void, ms: number): unknown; clear(t: unknown): void; hidden(): boolean }) {
  const line: Turn[] = [], drawn = new Map<object, number>()
  let holder: object | null = null, timer: unknown, ended = -Infinity, cost = 0, favoured = false, runs = 0
  const pointed = ({ el }: Grows) => !!el.closest("section, article")?.matches(":hover, :focus-within")
  const before = (a: Turn, b: Turn) => a.grows!.el.compareDocumentPosition(b.grows!.el) & 4 ? a : b
  function choose(): Turn {
    const longest = (all: Turn[]) => all.reduce((a, b) => { return drawn.get(b.row)! < drawn.get(a.row)! ? b : a })
    const fresh = line.filter((t) => !drawn.has(t.row))
    if (fresh.length) return fresh.reduce(before)
    const liked = favoured ? undefined : line.find((t) => pointed(t.grows!))
    return liked ?? longest(line)
  }
  function next() {
    clock.clear(timer)
    if (holder || !line.length) return
    let turn = line.find((t) => !t.grows)
    if (!turn) {
      if (clock.hidden()) return
      turn = choose()
      // alone, as in the chat, it has only its own pace (live-page.ts)
      const alone = drawn.size === (drawn.has(turn.row) ? 1 : 0) && line.length === 1 && !runs
      const wait = alone ? 0 : ended + Math.max(turn.grows!.first ? GAP.first : GAP.next, Math.min(GAP.most, cost * TIMES)) * (runs ? SLOWER : 1) - clock.now()
      if (wait > 0) { timer = clock.after(next, wait); return }
    }
    const { row, go, grows } = turn, began = clock.now()
    line.splice(line.indexOf(turn), 1)
    holder = row
    go((drew = true) => {
      if (holder !== row) return
      holder = null
      if (drew) {
        ended = clock.now(); cost = grows ? ended - began : 0
        if (grows) { favoured = !favoured && pointed(grows); drawn.set(row, ended) }
      }
      next()
    })
  }
  return {
    next,
    holder: () => holder,
    /** Somebody waits for a turn. */
    others: () => line.length > 0,
    join(row: object, grows?: Grows) { return new Promise<(drew?: boolean) => void>((go) => { line.push({ row, go, grows }); next() }) },
    leave(row: object) { drawn.delete(row); for (let i = line.length - 1; i >= 0; i--) if (line[i].row === row) line.splice(i, 1); if (holder === row) holder = null; next() },
    /** One more or one less is run by hand. */
    runs(by: 1 | -1) { runs += by; next() },
  }
}
const line = createLine({ now: () => performance.now(), after: (f, ms) => setTimeout(f, ms), clear: (t) => clearTimeout(t as number), hidden: () => typeof document !== "undefined" && document.hidden })
if (typeof document !== "undefined") document.addEventListener("visibilitychange", () => line.next())

const rows = new Set<Row>()
let timer: ReturnType<typeof setInterval> | undefined, last = 0

function beat() {
  const now = Date.now(), slept = now - last > BEAT * 2.5
  last = now
  // this page itself stood still (a sleeping computer, a hidden tab): nobody can be blamed for that
  if (slept) for (const r of rows) r.asked = 0
  const dead = [...rows].filter((r) => r.asked && now - r.asked > DEAD), guilty = dead.find((r) => r === line.holder())
  for (const r of dead) { r.asked = 0; r.strikes++ }
  for (const r of dead) r.it.down(guilty ? r === guilty : r.strikes > 1)
  for (const r of rows) if (!r.asked && !dead.includes(r)) { r.asked = now; r.it.ask() }
}

/** Puts a frame under watch. `turn` waits for its place in the line; what it gives must be called when that is done, with false when nothing was drawn. */
export function watch(it: Watched): { heard(): void; turn(grows?: Grows): Promise<(drew?: boolean) => void>; /** Others wait for theirs. */ others(): boolean; /** It is run by hand, or is no more. */ runs(on: boolean): void; /** Not asked until `heard` is called: there is no frame just now. */ rest(): void; stop(): void } {
  const row: Row = { it, asked: 0, strikes: 0 }
  let on = false
  const runs = (v: boolean) => { if (v !== on) { on = v; line.runs(v ? 1 : -1) } }
  const leave = () => {
    runs(false)
    rows.delete(row)
    line.leave(row)
    if (!rows.size) { clearInterval(timer); timer = undefined }
  }
  return {
    heard() {
      row.asked = 0
      rows.add(row)
      if (!timer) { last = Date.now(); timer = setInterval(beat, BEAT) }
    },
    turn: (grows) => line.join(row, grows),
    others: line.others,
    runs, rest: leave, stop: leave,
  }
}
