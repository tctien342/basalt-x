// Frames with pages that a model wrote, watched together. A script that never ends takes its frame's process with it, and browsers put all frames of this kind into one: so only
// one of them at a time gets something new to run, every frame is asked now and then whether it is alive, and when some are not, all of these are taken away. The one whose turn
// it was is to blame and stays away; the others begin again. Where a browser runs frames in the process of the page itself (Firefox, Safari) nobody can ask: there only the browser's own warning helps.

/** Asked so often, and given up after so long without an answer. */
export const BEAT = 1000, DEAD = 4000

export interface Watched { /** Asks the frame; its answer goes to `heard`. */ ask(): void; /** The frame is to go at once. `blamed`: for good, else it may begin again by itself after `AGAIN`. */ down(blamed: boolean): void }
export const AGAIN = 1500
interface Row { it: Watched; asked: number; strikes: number }

const rows = new Set<Row>(), line: { row: Row; go(free: () => void): void }[] = []
let holder: Row | null = null, timer: ReturnType<typeof setInterval> | undefined, last = 0

function next() {
  if (holder) return
  const turn = line.shift()
  if (!turn) return
  const row = turn.row
  holder = row
  turn.go(() => { if (holder === row) { holder = null; next() } })
}

function beat() {
  const now = Date.now(), slept = now - last > BEAT * 2.5
  last = now
  // this page itself stood still (a sleeping computer, a hidden tab): nobody can be blamed for that
  if (slept) for (const r of rows) r.asked = 0
  const dead = [...rows].filter((r) => r.asked && now - r.asked > DEAD), guilty = dead.find((r) => r === holder)
  for (const r of dead) { r.asked = 0; r.strikes++ }
  for (const r of dead) r.it.down(guilty ? r === guilty : r.strikes > 1)
  for (const r of rows) if (!r.asked && !dead.includes(r)) { r.asked = now; r.it.ask() }
}

/** Puts a frame under watch. `turn` waits until no other frame runs something new; what it gives must be called when that is done. */
export function watch(it: Watched): { heard(): void; turn(): Promise<() => void>; /** Not asked until `heard` is called: there is no frame just now. */ rest(): void; stop(): void } {
  const row: Row = { it, asked: 0, strikes: 0 }
  const leave = () => {
    rows.delete(row)
    for (let i = line.length - 1; i >= 0; i--) if (line[i].row === row) line.splice(i, 1)
    if (holder === row) { holder = null; next() }
    if (!rows.size) { clearInterval(timer); timer = undefined }
  }
  return {
    heard() {
      row.asked = 0
      rows.add(row)
      if (!timer) { last = Date.now(); timer = setInterval(beat, BEAT) }
    },
    turn: () => new Promise((go) => { line.push({ row, go }); next() }),
    rest: leave, stop: leave,
  }
}
