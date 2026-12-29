/**
 * The 3D picture (scene.ts) drawn small and flat on a 2D canvas, for beside a text that is read: the pipe seen from its side, a column a layer.
 * It shows the same data (`SceneData`) and every part of it: blocks, strands, the two rings, the bowl, the shell of copies, picks (dark blocks, lightning, braids),
 * search vectors, a training, and how the model is loaded or wakes. What is worked out without WebGL for the 3D picture is used here too. No React.
 */
import { BENCH, CELL, createBenches, PITCH, SQUARES } from "./benches"
import { arcs, glare, GLOW, JUMP, SHAPES, zigzag } from "./arcs"
import { coal, createEmbers, levels } from "./embers"
import type { SceneData } from "./scene"
import { CORNERS, createShield, HEXES, opening } from "./shield"
import { copyWaves } from "./shell"
import { LAYERS, layerX, LENGTH, lookups, pass, SIDE, spread, waves } from "./training"
import { afterglow, createDarts, DART, DARTS, endX, FLIGHT } from "./vectors"
import { SLOT_KEYS, SYSTEM_KEY, slotKey } from "@/lib/slots"

const ROWS = 6, CELLS = LAYERS * ROWS, INNER = 14, OUTER = 26, PLATES = INNER + OUTER, TILES = LAYERS * 4, OWN_K = 10, TAU = Math.PI * 2
export interface Cell { tier: number; heat: number }

/** The sampled experts of each layer in ROWS squares: the place most of them live in, and how much they are used. */
export function squares(tier: readonly number[], heat: readonly number[]): Cell[] {
  const layer = Math.ceil(Math.sqrt(tier.length / LAYERS)) ** 2, out: Cell[] = []
  for (let l = 0; l < LAYERS; l++) for (let r = 0; r < ROWS; r++) {
    const from = l * layer + Math.floor(r * layer / ROWS), to = Math.max(from + 1, l * layer + Math.floor((r + 1) * layer / ROWS)), many = [0, 0, 0, 0]
    let sum = 0
    for (let i = from; i < to; i++) if (tier[i] !== undefined) { many[Math.min(3, Math.max(0, tier[i]))]++; sum += heat[i] ?? 0 }
    out.push({ tier: many.some(Boolean) ? many.indexOf(Math.max(...many)) : -1, heat: sum / (to - from) })
  }
  return out
}
/** The plates of the bowl, seen from the side, from its middle outwards: a short row behind and a long one before it. `u`: -1..1 across, `r`: 0..1 from the middle. */
export const PLACES = [[INNER, 0.5], [OUTER, 1]].flatMap(([many, wide], front) => Array.from({ length: many }, (_, i) => { const u = ((i + 0.5) / many * 2 - 1) * wide; return { u, front, r: Math.abs(u) } })).sort((a, b) => a.r + a.front * 0.3 - b.r - b.front * 0.3)
/** Plates that stand for the rows held in RAM. The outermost stay the SSD's. */
export const held = (filled: number) => Math.round(Math.min(1, Math.max(0, filled)) * (PLATES - 6))
/** Squares a slot may pick with a share of the experts; the same ones each time, and others for another slot. */
const TURN = spread(CELLS, ROWS)
export const picks = (cell: number, slot: number, keep: number) => keep > 0.999 || (TURN[cell] + slot * 0.618) % 1 < keep

const EMPTY: SceneData = { tier: [], heat: [], streams: [], live: false, training: null, asleep: false, filled: 1, waking: false, table: null, copies: null, index: null }
/** Something on its way from one place to another; `at` is 0..1 while it goes. */
interface Going { from: [number, number]; to: [number, number]; at: number; hue: string; cell: number }

export function createSketch(canvas: HTMLCanvasElement, still = false) {
  const c = canvas.getContext("2d"), slots = SLOT_KEYS.length, zero = () => new Array<number>(slots).fill(0), any = (n: number) => Math.floor(Math.random() * n)
  let data = EMPTY, cells: Cell[] = [], ink: Record<string, string> = {}, light = false, last = 0, time = 0
  const on = zero(), way = zero(), due = zero(), burst = zero(), keep = zero().map(() => 1), lone = zero()
  const shown: number[] = [], shade = new Array<number>(CELLS).fill(1), struck = Array.from({ length: CELLS }, () => ({ much: 0, hue: "" })), hot = Array.from({ length: PLATES }, () => ({ much: 0, hue: "" }))
  const tiles = spread(TILES, TILES).map((order, i) => ({ order, x: Math.floor(i / 4) + (i % 2 ? 0.25 : -0.25), up: i % 4 < 2, much: 0 }))
  const darts = createDarts(Math.random, still), mouth = [0, 0], embers = createEmbers(Math.random, still), shield = createShield(still), benches = createBenches(still), fever = [0, 0, 0, 0]
  let bolts: Going[] = [], sparks: Going[] = [], zaps: Going[] = []   // of `zaps` the age in seconds, below 0 while it waits
  let room = 0, stored = 0, copying = 0, asked = 0, beat = 0, depth = 1, wound = 0, done = 0, clock = 0, trained = 0, full = -1, ready = -1, busy = true
  const theme = () => {
    const css = getComputedStyle(canvas); light = document.documentElement.dataset.theme === "light"
    ink = Object.fromEntries([...SLOT_KEYS, SYSTEM_KEY, "gpu0", "gpu1", "ram", "err", "ok", "warn", "read", "ember", "fg", "fg-2", "fg-3"].map((n) => [n, css.getPropertyValue(`--${n}`)]))
  }
  theme()

  function draw(now: number) {
    const w = canvas.clientWidth, h = canvas.clientHeight, dpr = Math.min(2, devicePixelRatio || 1), dt = still ? 0 : Math.min(0.1, (now - last) / 1000), toward = (speed: number) => (still ? 1 : 1 - Math.exp(-dt * speed)), slow = toward(2.5)
    last = now
    if (!c || !w || !h) return
    if (canvas.width !== Math.round(w * dpr)) canvas.width = Math.round(w * dpr)
    if (canvas.height !== Math.round(h * dpr)) canvas.height = Math.round(h * dpr)
    c.setTransform(dpr, 0, 0, dpr, 0, 0); c.clearRect(0, 0, w, h)
    time += dt
    // the places of the 3D picture seen from its side: along the pipe, and up
    const left = w * 0.17, wide = w - 2 * left, step = wide / LAYERS, tall = h * 0.44, mid = h * 0.385, row = tall / ROWS, box = Math.min(step, row) * 0.68
    const X = (x: number) => w / 2 + (x / LENGTH) * (wide - step), Y = (y: number) => mid - (y / SIDE) * tall, col = (l: number) => X(layerX(l)), line = (r: number) => mid - tall / 2 + (r + 0.5) * row
    const lid = tall * 0.68, bowl = (p: { u: number; front: number }): [number, number] => [w / 2 + p.u * (w / 2 - 9), h * (p.front ? 0.84 + 0.12 * (1 - p.u * p.u) : 0.835 + 0.14 * (0.25 - p.u * p.u))]
    const stroke = (points: readonly (readonly [number, number])[], hue: string, much: number, thick: number, cap: CanvasLineCap = "round") => {
      if (much < 0.01) return
      c.lineCap = cap
      c.globalAlpha = Math.min(1, much); c.strokeStyle = hue; c.lineWidth = thick; c.beginPath(); points.forEach((p, i) => (i ? c.lineTo(p[0], p[1]) : c.moveTo(p[0], p[1]))); c.stroke()
    }
    const block = (x: number, y: number, width: number, height: number, hue: string, much: number) => { if (much < 0.01) return; c.globalAlpha = Math.min(1, much); c.fillStyle = hue; c.fillRect(x - width / 2, y - height / 2, width, height) }
    const strike = (cell: number, hue: string) => { struck[cell] = { much: 1, hue } }
    const works = (i: number) => { const m = data.streams[i]?.mode; return m === "read" || m === "write" }, hue = (i: number) => ink[slotKey(i, data.streams[i]?.system)]
    const awake = data.live && !data.asleep, t = data.training, asks = data.streams.some((s) => s.mode !== "off")

    // how much of the model is in place, and the light that goes along with it
    full = full < 0 || still ? data.filled : full + (data.filled - full) * toward(1.3)
    if (data.filled === 1 && full > 0.999) full = 1
    const loads = data.filled < 1 && full > 0.004
    if (loads || data.waking) ready = 0
    else if (ready >= 0) ready = ready > 1.5 ? -1 : ready + dt
    const sweep = still ? -9 : data.waking ? ((time * 0.55) % 1) * 1.5 - 0.25 : loads ? full * 1.05 : ready > 0 ? ready * 1.1 - 0.2 : -9

    for (let i = 0; i < slots; i++) {
      const s = data.streams[i], reads = s?.mode === "read", hold = s?.mode === "hold"
      on[i] += ((works(i) ? 0.5 + 0.5 * s.rate : hold ? 0.3 : 0) - on[i]) * slow
      lone[i] += ((awake && full === 1 && !asks && !data.index && i < data.streams.length ? 1 : 0) - lone[i]) * slow
      if (!hold) way[i] += dt * shield.brake(0) * (s?.system ? 130 : reads ? 62 : works(i) ? 40 : 24)
      if (s && s.mode !== "off") keep[i] += ((s.keep ?? (hold ? keep[i] : 1)) - keep[i]) * slow
    }
    // the lookups: rows held in RAM light a plate that stands for them in the colour of the slot, those of the SSD a dark one in white
    const inRam = data.table ? held(data.table.filled) : 0
    for (let i = 0; i < slots; i++) {
      const s = data.streams[i], many = works(i) ? lookups(s.mode as "read" | "write", s.rate) * 0.4 : 0
      due[i] = still ? (many ? 3 : 0) : many ? due[i] + dt * many : 0
      for (; due[i] >= 1; due[i]--) {
        const ssd = data.table !== null && (!inRam || Math.random() < data.table.ssd), p = !data.table ? any(PLATES) : ssd ? inRam + any(PLATES - inRam) : any(inRam), cell = any(CELLS), by = ssd ? ink.fg : hue(i)
        hot[p] = { much: 1, hue: by }; bolts.push({ from: bowl(PLACES[p]), to: [col(Math.floor(cell / ROWS)), line(cell % ROWS)], at: still ? 0.7 : 0, hue: by, cell })
      }
      // a token that uses as many experts as it needs: lightning between that many places of its layer
      const f = awake && s?.mode === "write" ? s.k : undefined
      burst[i] = !f ? 0 : still ? 1 : burst[i] + dt * (0.8 + s.rate)
      for (; f && burst[i] >= 1; burst[i]--) {
        const l = any(LAYERS), top = l / LAYERS >= 2 / 3 ? f.most : Math.min(f.most, OWN_K), many = Math.round(Math.max(f.least, Math.min(top, f.mean ? f.mean + (Math.random() - 0.5) * 4 : f.least + Math.random() * (top - f.least))))
        const mine = Array.from({ length: ROWS }, (_, r) => l * ROWS + r).filter((b) => picks(b, i, keep[i])); if (!mine.length) continue
        const used = Array.from({ length: many }, (_, n) => { const cell = mine[n % mine.length]; return { cell, at: [col(l) + (Math.random() - 0.5) * step * 1.5, line(cell % ROWS) + (Math.random() - 0.5) * row * 0.6] as [number, number] } })
        strike(used[0].cell, hue(i))
        arcs(used.map((u) => u.at)).forEach(({ from, to, wait }, n) => zaps.push({ from: used[from].at, to: used[to].at, at: still ? 0.1 : -wait * JUMP - 1e-4, hue: n + 1 < OWN_K ? hue(i) : ink.fg, cell: used[to].cell }))
      }
    }
    // the 2-bit copies: how many are there, and how many are used
    const k = data.copies, wave = copyWaves(k && awake ? k.used : 0)
    room += ((k?.room ?? 0) - room) * toward(1.6); stored += (Math.min(k?.held ?? 0, k?.room ?? 0) - stored) * toward(1.6)
    copying = !wave.many || stored < 0.002 ? 0 : still ? 3 : copying + dt * wave.many
    for (; copying >= 1 && k; copying--) {
      let l = 0
      for (let rest = Math.random() - (k.layers[0] ?? 0); l < LAYERS - 1 && rest > 0; rest -= k.layers[l] ?? 0) l++
      const there = tiles.slice(l * 4, l * 4 + 4).filter((n) => n.order < stored), tile = there[any(there.length)]
      if (!tile) continue
      tile.much = 1
      const r = tile.up ? any(3) : ROWS - 1 - any(3)
      sparks.push({ from: [w / 2 + ((tile.x + 0.5) / LAYERS - 0.5) * wide, mid + (tile.up ? -lid : lid)], to: [col(l), line(r)], at: still ? 0.5 : 0, hue: ink.ram, cell: l * ROWS + r })
    }
    // a training: it comes and goes, and its light runs as in the 3D picture
    trained += ((t ? 1 : 0) - trained) * slow
    if (t) { wound = still ? 1 : Math.min(1, wound + dt * 0.4); done += ((t.mode === "done" ? 1 : t.done) - done) * slow; if (wound === 1) clock += dt } else if (trained < 0.02) wound = done = clock = 0
    const learn = ink[t?.mode === "failed" ? "err" : t?.mode === "stopped" ? "fg-3" : "ok"], p = pass(t?.kind ?? "lora", !t || still || wound < 1 ? "rest" : t.mode, clock), pack = t?.kind === "pack"
    if (data.index) depth = data.index.depth
    darts.step(dt, awake && !asks && !t ? data.index : null, asks, toward)
    const shots = darts.darts(), flying: number[] = []
    for (let i = 0; i < shots.length; i += DART) if (shots[i] < FLIGHT + 1) flying.push(i)
    for (const [i, mode] of (["read", "write"] as const).entries()) mouth[i] += (Math.max(0, ...data.streams.map((s) => (s.mode === mode ? 0.55 + 0.45 * s.rate : 0))) - mouth[i]) * toward(2)

    const burning = awake ? data.hot : null
    for (const [n, to] of [...levels(burning), burning?.table ?? 0].entries()) fever[n] += (to - fever[n]) * toward(1.3)
    shield.step(dt, awake ? data.guard ?? 0 : 0)
    embers.step(dt, cells.map((x) => x.tier), fever.slice(0, 3))

    busy = !!burning || shield.show > 0.01 || asks || !!data.index || !!t || data.waking || loads || ready >= 0 || trained > 0.02 || darts.show > 0.01 || bolts.length + sparks.length + zaps.length > 0

    // ---- from back to front ----
    const gate = (side: number, half: number) => {
      const x = X(side * DARTS.gate), i = side < 0 ? 0 : 1, lit = Math.max(mouth[i], i ? darts.show * 0.6 : 0)
      for (const [size, much] of [[1, 1], [0.93, 0.45]]) for (const [colour, alpha] of [[ink["fg-3"], 0.55 * (1 - lit)], [mouth[i] > 0.02 ? ink[i ? "ember" : "read"] : ink.fg, lit]] as const) {
        c.globalAlpha = Math.min(1, alpha * much * (half ? 1 : 0.55)); c.strokeStyle = colour; c.lineWidth = 1.1; c.beginPath(); c.ellipse(x, mid, h * 0.045 * size, (DARTS.ring / SIDE) * tall * 0.86 * size, 0, half ? -Math.PI / 2 : Math.PI / 2, half ? Math.PI / 2 : Math.PI * 1.5); c.stroke()
      }
      // the device guard: the ring turns, burns, and its web of hexagons spreads inwards
      if (shield.show > 0.01) {
        const high = (DARTS.ring / SIDE) * tall * 0.86, broad = h * 0.045, a = -side * (still ? 0.3 : time * 0.9), cos = Math.cos(a), sin = Math.sin(a), hole = opening(shield.show), wave = still ? 0.6 : 1 - ((time * 0.5) % 1)
        for (const [p, q] of HEXES) {
          const far = Math.hypot(p, q); if (far < hole || (p * cos - q * sin > 0) !== !!half) continue
          stroke(CORNERS.map(([u, v]) => { const m = p + u, n = q + v; return [x + (m * cos - n * sin) * broad, mid + (m * sin + n * cos) * high] as const }), ink.warn, Math.min(1, shield.show * 5) * (half ? 0.9 : 0.5) * (0.45 + 0.55 * Math.exp(-(((far - wave) * 5) ** 2))), 1)
        }
        c.globalAlpha = Math.min(1, shield.show * 4) * (half ? 0.95 : 0.5); c.strokeStyle = ink.warn; c.lineWidth = 1.6; c.beginPath(); c.ellipse(x, mid, broad, high, 0, half ? -Math.PI / 2 : Math.PI / 2, half ? Math.PI / 2 : Math.PI * 1.5); c.stroke()
      }
    }
    gate(-1, 0); gate(1, 0)

    // the coil of a LoRA: as much of it is lit as its steps are made, and the light of a step runs through it
    const coil = (front: boolean) => {
      if (!t || pack) return
      const many = 180, reach = LENGTH / 2 + 0.55, at = (n: number): [number, number] => [X(-reach + 2 * reach * n / many), mid - Math.cos(n / many * 9 * TAU) * tall * 0.62]
      for (let n = 0; n < many * wound; n += 2) if (Math.sin((n + 1) / many * 9 * TAU) > 0 === front) {
        const x = -reach + 2 * reach * (n + 1) / many, near = p.strength * Math.exp(-((x - p.at) ** 2) * 0.5), lit = n / many < done
        stroke([at(n), at(n + 1), at(n + 2)], lit || near > 0.1 ? learn : ink["fg-3"], trained * (front ? 1 : 0.5) * ((lit ? 0.75 : 0.32) + 0.6 * near), 1.3 + 1.2 * near)
      }
    }
    coil(false)

    // the strands of the slots, straight through the lanes between the rows. With LoRA adapters they are wound from several threads; work that waits stands still
    const strand = (y: number, slot: number, threads: number) => {
      c.lineCap = "round"; c.beginPath()
      for (let n = 0; n < threads; n++) { if (threads === 1) { c.moveTo(-6, y); c.lineTo(w + 6, y) } else for (let x = -6; x <= w + 6; x += 4) { const at = y + Math.sin(x * 0.13 + (n / threads) * TAU - way[slot] * 0.03) * 2.6; if (x < 0) c.moveTo(x, at); else c.lineTo(x, at) } }
    }
    for (let i = 0; i < slots; i++) {
      const s = data.streams[i], lane = (n: number) => mid - tall / 2 + (((i + n * 2) % (ROWS - 1)) + 1) * row
      for (let n = 0; n < 3 && on[i] > 0.02; n++) {
        strand(lane(n), i, 1 + Math.min(2, s?.loras ?? 0)); c.strokeStyle = hue(i)
        c.globalAlpha = 0.16 * on[i]; c.lineWidth = 1; c.stroke()
        c.globalAlpha = 0.9 * on[i]; c.lineWidth = s?.loras ? 1.1 : s?.mode === "read" ? 2 : 1.3; c.setLineDash(s?.mode === "read" ? [24, 34 + 12 * n] : [15, 46 + 14 * n]); c.lineDashOffset = -way[i] - n * 23; c.stroke(); c.setLineDash([])
      }
      // nobody asks: a stray one now and then
      if (lone[i] > 0.02 && !still) { strand(lane(0), i, 1); c.strokeStyle = hue(i); c.globalAlpha = 0.5 * lone[i]; c.lineWidth = 1; c.setLineDash([12, w * 1.9]); c.lineDashOffset = -way[i] - i * w * 0.6; c.stroke(); c.setLineDash([]) }
    }

    // the shell of 2-bit copies: as much of it stands as there is room for, and what is held is brighter
    for (const n of tiles) {
      const there = Math.min(1, Math.max(0, (room - n.order) * 30)), holds = Math.min(1, Math.max(0, (stored - n.order) * 30))
      block(w / 2 + ((n.x + 0.5) / LAYERS - 0.5) * wide, mid + (n.up ? -lid : lid), step * 0.36, 2.5 + n.much, ink.ram, there * (data.asleep ? 0.2 : 0.14 + 0.36 * holds + 0.5 * n.much))
      n.much *= 1 - toward(4)
    }

    const lists = keep.some((k, s) => works(s) && k < 0.999)
    for (const [i, cell] of cells.entries()) {
      const l = Math.floor(i / ROWS), r = i % ROWS, along = (l + 1) / LAYERS, here = along <= full + 0.001 ? (data.asleep ? 0.12 : 0.26 + 0.74 * Math.min(1, cell.heat * 1.5)) : 0.05
      // what no slot at work may pick goes dark
      const may = !lists || keep.some((k, s) => works(s) && picks(i, s, k))
      shade[i] += ((may ? 1 : 0.22) - shade[i]) * slow; shown[i] = (shown[i] ?? here) + (here - (shown[i] ?? here)) * slow
      // the wave of a slot at work goes through the layers, in the squares it may pick
      let much = 0, by = ""
      const add = (v: number, colour: string) => { if (v > much) { much = v; by = colour } }
      for (let s = 0; s < slots; s++) if (on[s] > 0.02 && data.streams[s]?.mode !== "hold" && picks(i, s, keep[s])) { const d = l - ((way[s] / 9 + s * 5) % (LAYERS + 8)) + 3; add(Math.exp(-d * d * (d > 0 ? 1.6 : 0.35)) * on[s], hue(s)) }
      if (trained > 0.02) add(trained * p.strength * Math.exp(-((pack ? (p.at / LENGTH - (0.5 - (r + 0.5) / ROWS)) * 5 : (layerX(l) - p.at) * 0.9) ** 2)) * (pack && p.lift < 0.9 ? 0 : 1), learn)
      add(0.85 * Math.exp(-(((along - sweep) * 9) ** 2)), ink[ready > 0 ? "ok" : "read"])
      add(struck[i].much, struck[i].hue)
      struck[i].much *= 1 - toward(3.5)
      const own = ink[["gpu0", "gpu1", "ram", "err"][cell.tier] ?? "fg-3"], x = col(l), y = line(r), size = box * (1 + 0.25 * much)
      // a ray of the search vectors lights a square in its own colour, in the layers that are computed
      let flash = 0
      if (layerX(l) <= endX(depth) + 0.05) for (const n of flying) flash = Math.max(flash, afterglow(shots[n], layerX(l)) * Math.exp(-((Y(shots[n + 1]) - y) ** 2) / (row * row)))
      flash *= darts.show
      const burns = cell.tier < 3 ? fever[cell.tier] ?? 0 : 0   // what is throttled glows like coal instead
      block(x, y, size * (1 + 0.2 * flash), size * (1 + 0.2 * flash), own, shown[i] * shade[i] * (1 - Math.min(1, burns * 1.3)) + flash * 0.7)
      if (burns > 0.02) block(x, y, size, size, ink.err, burns * (0.4 + coal(still ? 0 : time, TURN[i])))
      if (much > 0.05) block(x, y, size, size, by, much * 0.85)
    }

    // the bowl: the plates of the n-gram table; for a knowledge pack each is a name, lit once it is learnt
    asked += (data.streams.reduce((sum, s) => sum + lookups(s.mode, s.rate), 0) - asked) * toward(1.5)
    const ripple = waves(awake ? asked : 0), names = pack ? t.names : []
    beat = still ? 0 : (beat + dt / ripple.every) % 1
    for (const [n, place] of PLACES.entries()) {
      const [x, y] = bowl(place), front = beat * ripple.every * ripple.speed * 1.2, ring = still || data.asleep ? 0 : ripple.strong * Math.exp(-(((place.r - front) * 9) ** 2)), ram = n < inRam, size = (w / OUTER) * (place.front ? 0.66 : 0.4)
      let learnt = 0, of = 0
      for (let i = n; i < names.length; i += PLATES) { of++; learnt += names[i].learnt ? 1 : 0 }
      const high = place.front ? 3.5 : 2.5, rest = data.asleep && !pack ? 0.14 : ram ? 0.42 : 0.26
      block(x, y, size, high, ram ? ink.ram : ink["fg-3"], (rest + 0.7 * ring) * (pack ? 1 - 0.6 * trained : 1))
      if (of) block(x, y, size, high, learn, trained * (0.12 + 0.85 * learnt / of))
      if (fever[3] > 0.02) block(x, y, size, high, ink.err, 0.8 * fever[3] * coal(still ? 0 : time, (n * 0.618) % 1))
      if (hot[n].much > 0.02) { block(x, y, size, high, hot[n].hue, hot[n].much); hot[n].much *= 1 - toward(2) }
    }
    // the light of a pack: rays from the bowl to the blocks, and back
    if (pack && p.strength > 0 && p.lift < 1.3) for (let i = 0; i < 12; i++) {
      const [fx, fy] = bowl({ u: (i + 0.5) / 6 - 1, front: 1 }), to = [col((i + 0.5) / 12 * LAYERS - 0.5), mid + tall / 2], u = p.lift + (p.way < 0 ? (i * 5 % 12) / 12 * 0.5 : 0), a = Math.min(1, Math.max(0, u - 0.25)), b = Math.min(1, Math.max(0, u + 0.1))
      if (b > a) stroke([[fx + (to[0] - fx) * a, fy + (to[1] - fy) * a], [fx + (to[0] - fx) * b, fy + (to[1] - fy) * b]], learn, trained * p.strength, 1.4)
    }

    // the lights on their way: lookups from the bowl, copies from the shell
    const go = (all: Going[], speed: number, tail: number, thick: number, bend: boolean) => all.filter((g) => {
      const at = (u: number): [number, number] => { const v = bend ? u * u * (3 - 2 * u) : u; return [g.from[0] + (g.to[0] - g.from[0]) * v, g.from[1] + (g.to[1] - g.from[1]) * u] }, head = Math.min(1, g.at), end = Math.min(1, Math.max(0, g.at - tail)), steps = bend ? 6 : 1
      stroke(Array.from({ length: steps + 1 }, (_, n) => at(end + (head - end) * n / steps)), g.hue, 0.9 * Math.min(1, (1 + tail - g.at) * 2.5), thick)
      if (g.at < 1 && g.at + dt * speed >= 1) strike(g.cell, g.hue)
      g.at += dt * speed
      return !still && g.at < 1 + tail
    })
    bolts = go(bolts, 1.6, 0.45, 1.3, true); sparks = go(sparks, 2.6, 0.6, 1.5, false)
    // the lightning, last of what is in the blocks
    zaps = zaps.filter((z) => {
      if (z.at < 0 && z.at + dt >= 0) strike(z.cell, z.hue)
      z.at += dt
      const much = glare(z.at), points = much ? zigzag(z.from, z.to, z.to[0] + z.to[1] * 7 + Math.floor(z.at * SHAPES)) : []
      stroke(points, z.hue, 0.45 * much, 3.2); stroke(points, light ? z.hue : ink.fg, much, 1.1)
      return !still && z.at < GLOW
    })
    coil(true)
    for (const e of embers.all) {
      const x = col(Math.floor(e.block / ROWS)) + (e.own - 0.5) * step + Math.sin(e.life * 7 + e.own * 40) * 3 * e.life, y = line(e.block % ROWS) - e.life * tall * (0.3 + 0.35 * e.own)
      block(x, y, 1.8, 1.8, e.life < 0.4 ? ink.ember : ink.err, Math.min(1, e.life * 16) * (1 - e.life))
    }

    // the search vectors: rays through all layers, and the motes they become at the ring (as `DART_VS` and `MOTE_VS`)
    for (let i = 0; i < shots.length && darts.show > 0.01; i += DART) {
      const age = shots[i], own = shots[i + 3], card = ink[own < 0.5 ? "gpu0" : "gpu1"], y = Y(shots[i + 1]), head = Math.min(DARTS.gate, DARTS.from + DARTS.speed * age), pieces = 9
      if (age < FLIGHT + 1) for (let n = 0; n < pieces; n++) {
        const a = DARTS.from + (head - DARTS.from) * n / pieces, b = DARTS.from + (head - DARTS.from) * (n + 1) / pieces, much = afterglow(age, b) * darts.show
        stroke([[X(a), y], [X(b), y]], card, 0.3 * much, 3.4, "butt"); stroke([[X(a), y], [X(b), y]], light ? card : ink.fg, 0.95 * much, 1, "butt")
      }
      const since = age - FLIGHT
      for (let n = 0; n < DARTS.motes && since > 0; n++) {
        const one = (own * 13.7 + n * 0.377) % 1, two = (one * 9.31 + 0.17) % 1, life = DARTS.life * (n ? 0.4 + 0.5 * two : 0.8 + 0.2 * two), gone = 1 - Math.min(1, since / life), slowed = 1 - Math.exp(-since * (1.7 + one))
        const a = Math.atan2(shots[i + 2], shots[i + 1]) + (one - 0.5) * 0.9 + since * (0.1 + 0.08 * two), high = Math.cos(a) * DARTS.ring * 0.86 * (n ? 0.55 + 0.5 * two : 0.9 + 0.12 * two), x = X(DARTS.gate + (0.1 + 1.5 * two * two + Math.sin(since * 0.9 + one * 40) * 0.12) * slowed), yy = y + (Y(high) - y) * slowed
        if (!gone) continue
        const size = (n ? 0.7 : 1.15) * (0.6 + 0.4 * gone) + (n ? 0 : 2 * Math.exp(-since * 11)), tint = light || (one * 7.9) % 1 > 0.5 ? card : ink.fg
        for (const [r, much] of [[2.6, 0.16], [1, 0.95]]) { c.globalAlpha = Math.min(1, much * Math.min(1, gone * 1.6) * darts.show); c.fillStyle = tint; c.beginPath(); c.arc(x, yy, size * r, 0, TAU); c.fill() }
      }
    }
    gate(-1, 1); gate(1, 1)
    // the sandboxes: tiles with small squares along the foot
    benches.step(dt, data.live ? data.benches ?? [] : [], SLOT_KEYS.flatMap((_, i) => [i, 0, 0]), [-1, 0, 0], data.asleep ? 1 : 0)
    const foot = benches.tiles(), small = benches.squares(), each = foot.length / BENCH, size = Math.min(15, w / 16)
    for (let n = 0; n < Math.min(each, 12); n++) {
      const [px, pz, there, work, who] = foot.subarray(n * BENCH), x = w / 2 + (n - (Math.min(each, 12) - 1) / 2) * size * 1.5, y = h - size * 0.62, colour = who > -0.5 ? ink[slotKey(Math.round(who))] : ink["fg-2"]
      c.globalAlpha = there * (0.45 + 0.5 * work); c.strokeStyle = colour; c.lineWidth = 1; c.strokeRect(x - size / 2, y - size * 0.4, size, size * 0.8)
      for (let i = 0; i < SQUARES; i++) { const [sx, sz, , light] = small.subarray((n * SQUARES + i) * CELL), part = size * 0.215; block(x + ((sx - px) / PITCH) * part, y + ((sz - pz) / PITCH) * part * 0.8, part * 0.72, part * 0.6, colour, Math.min(1, light)) }
    }
    busy ||= benches.working
    c.globalAlpha = 1
  }
  return { draw, theme, /** Something goes on; else only a stray strand moves. */ get busy() { return busy }, update(d: SceneData) { data = d; cells = squares(d.tier, d.heat) } }
}
