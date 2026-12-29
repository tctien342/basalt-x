/** One part of the 3D picture, drawn small and alone on a 2D canvas for its explanation. It moves as the part does in the picture, from the same data; what does not go on now is shown as it would be. No React. */
import type { Part, SceneData } from "@/scene/scene"
import { CORNERS, HEXES, opening } from "@/scene/shield"
import { arcs, glare, JUMP, SHAPES, zigzag } from "@/scene/arcs"
import { createBenches, CUBE, GUST, gustAt, LONG } from "@/scene/benches"
import { coal } from "@/scene/embers"
import { SLOT_KEYS, SYSTEM_KEY, slotKey } from "@/lib/slots"

const TAU = Math.PI * 2, SLABS = 5, SIDE = 3, INK = [...SLOT_KEYS, SYSTEM_KEY, "gpu0", "gpu1", "ram", "err", "read", "ember", "ok", "fg", "fg-3", "line-strong"]
/** A number that looks random and stays the same for the same `i`. */
const any = (i: number) => { const v = Math.sin(i * 127.1 + 11.7) * 43758.5453; return v - Math.floor(v) }
type P = readonly [number, number]
/** Where the sandboxes stand in their drawing, and half their edge. */
const BESIDE = [[-3, -0.9, 1.5], [2.7, -1.5, 1.6], [-2.6, 1.7, -0.6], [0.4, -1.9, 2]], BOX = 0.5

export function createArt(canvas: HTMLCanvasElement, part: Part) {
  const c = canvas.getContext("2d")
  let ink: Record<string, string> = {}, time = any(part.length) * 9, last = 0, boxes: ReturnType<typeof createBenches> | null = null
  const theme = () => { const css = getComputedStyle(canvas); ink = Object.fromEntries(INK.map((n) => [n, css.getPropertyValue(`--${n}`)])) }
  theme()

  /** `on`: from the readings. Else as an example. */
  function draw(now: number, d: SceneData, on: boolean, still = false) {
    const w = canvas.clientWidth, h = canvas.clientHeight, dpr = Math.min(2, devicePixelRatio || 1)
    const dt = Math.min(0.1, (now - last) / 1000)
    if (!still) time += dt
    last = now
    if (!c || !w || !h) return
    if (canvas.width !== Math.round(w * dpr)) canvas.width = Math.round(w * dpr)
    if (canvas.height !== Math.round(h * dpr)) canvas.height = Math.round(h * dpr)
    c.setTransform(dpr, 0, 0, dpr, 0, 0); c.clearRect(0, 0, w, h); c.lineCap = "round"

    // the camera of the large picture: from the left and a little above, swaying
    const yaw = -0.62 + Math.sin(time * 0.4) * 0.12, cy = Math.cos(yaw), sy = Math.sin(yaw), ct = Math.cos(0.36), st = Math.sin(0.36), size = w / 7.4
    const low = part === "table" || (part === "training" && d.training?.kind === "pack") ? 0.9 : 0
    const at = (x: number, y: number, z: number): P => { const a = x * cy - z * sy, b = x * sy + z * cy; return [w / 2 + a * size, h / 2 - ((y + low) * ct - b * st) * size] }
    const near = (x: number, z: number) => x * sy + z * cy
    const line = (points: P[], colour: string, alpha: number, wide: number) => { c.globalAlpha = alpha; c.strokeStyle = colour; c.lineWidth = wide; c.beginPath(); points.forEach((p, i) => (i ? c.lineTo(...p) : c.moveTo(...p))); c.stroke() }
    const dot = (p: P, r: number, colour: string, alpha: number) => { c.globalAlpha = alpha; c.fillStyle = colour; c.beginPath(); c.arc(p[0], p[1], r, 0, TAU); c.fill() }
    const X = (l: number) => (l / (SLABS - 1) - 0.5) * 4.4
    const tier = (i: number) => ink[["gpu0", "gpu1", "ram", "err"][d.tier.length ? d.tier[Math.floor((i / (SLABS * SIDE * SIDE)) * d.tier.length)] : Math.floor(any(i) * 3)] ?? "fg-3"]
    const heat = (i: number) => { const from = Math.floor((i / (SLABS * SIDE * SIDE)) * d.heat.length), some = d.heat.slice(from, from + 6); return some.length ? Math.max(...some) : 0 }
    /** The blocks, from the far ones to the near. `look`: colour and light of one. */
    const slabs = (look: (i: number, l: number) => [string, number, number?], half = 0.3) => {
      const all = Array.from({ length: SLABS * SIDE * SIDE }, (_, i) => ({ i, l: Math.floor(i / 9), y: 1 - (Math.floor(i / 3) % 3), z: (i % 3) - 1 }))
      for (const b of all.sort((p, q) => near(X(p.l), p.z * 0.85) - near(X(q.l), q.z * 0.85) || p.y - q.y)) {
        const [colour, light, grow = 1] = look(b.i, b.l), k = half * grow, x = X(b.l), y = b.y * 0.85, z = b.z * 0.85, t = 0.09
        c.fillStyle = colour
        // three faces: the front one, the narrow side, the top
        for (const [f, a] of [[[[x - t, y - k, z - k], [x - t, y + k, z - k], [x - t, y + k, z + k], [x - t, y - k, z + k]], 1], [[[x - t, y - k, z + k], [x + t, y - k, z + k], [x + t, y + k, z + k], [x - t, y + k, z + k]], 0.55], [[[x - t, y + k, z - k], [x + t, y + k, z - k], [x + t, y + k, z + k], [x - t, y + k, z + k]], 0.8]] as const) {
          c.globalAlpha = light * a; c.beginPath(); f.forEach((p, n) => { const q = at(p[0], p[1], p[2]); if (n) c.lineTo(...q); else c.moveTo(...q) }); c.closePath(); c.fill()
        }
      }
    }
    const ghost = (alpha = 0.16) => slabs(() => [ink["fg-3"], alpha])
    const works = d.streams.flatMap((s, slot) => (s.mode === "off" ? [] : [{ ...s, slot }])), shown = on && works.length ? works : [{ mode: "read" as const, rate: 0.7, slot: 0 }, { mode: "write" as const, rate: 0.6, slot: 1 }]
    const hue = (s: { slot: number; system?: boolean }) => ink[slotKey(s.slot, s.system)]
    /** A way through the pipe, 0..1 along it: drawn in at the left, straight between the blocks, apart at the right. */
    const lane = (k: number, p: number): P => { const x = -3.5 + 7 * p, wide = 1 + 0.35 * Math.max(0, Math.abs(x) - 2.3), y = [-0.42, 0.42][k % 2] + (any(k) - 0.5) * 0.3, z = [-0.42, 0.42, 1.2][k % 3]; return at(x, y * wide * (1 + 0.5 * Math.max(0, Math.abs(x) - 2.3)), z * wide) }
    const strand = (k: number, p: number, long: number, colour: string, alpha: number, wide: number, weave = 0) => {
      const pts: P[] = []
      for (let i = 0; i <= 14; i++) { const q = p - long * (1 - i / 14); if (q < 0 || q > 1) continue; const [a, b] = lane(k, q); pts.push([a, b + (weave ? Math.sin(q * 34 + weave) * 2.2 : 0)]) }
      if (pts.length > 1) { line(pts, colour, alpha * 0.3, wide * 2.6); line(pts, colour, alpha, wide) }
    }
    const wind = (list: readonly { mode: string; rate: number; slot: number; system?: boolean }[], weave = false) => {
      for (const [n, s] of list.entries()) for (let i = 0; i < (s.mode === "read" ? 4 : 3); i++) {
        const k = n * 5 + i, speed = s.mode === "hold" ? 0 : s.mode === "read" ? 0.42 : 0.26, p = (time * speed + any(k + 3)) % 1.3
        for (let t = 0; t < (weave ? 3 : 1); t++) strand(k, p, s.mode === "read" ? 0.34 : 0.22, weave ? [hue(s), ink.s3, ink.s2][t] : hue(s), 0.9, s.mode === "read" ? 1.7 : 1, weave ? 1 + t * 2.1 : 0)
      }
    }
    const BOTTOM = -2, plate = (ring: number, a: number): [number, number, number] => { const r = 0.9 + ring * 0.52; return [Math.cos(a) * r * 1.25, BOTTOM + ring * 0.14, Math.sin(a) * r * 0.95] }
    /** The bowl. `light`: how a plate shines, none for the plain look. */
    const bowl = (look: (ring: number, n: number) => [string, number]) => {
      for (let ring = 0; ring < 5; ring++) for (let n = 0, many = 10 + ring * 5; n < many; n++) {
        const [x, y, z] = plate(ring, (n / many) * TAU + time * (0.16 - ring * 0.02)), [colour, alpha] = look(ring, n), p = at(x, y, z)
        c.globalAlpha = alpha; c.fillStyle = colour; c.fillRect(p[0] - 1.5, p[1] - 0.9, 3, 1.8)
      }
    }
    /** Rays from plates into the blocks, one after the other. */
    const beams = (colour: (i: number) => string, many: number) => {
      for (let i = 0; i < many; i++) {
        const turn = time * 0.75 + i / many, k = Math.floor(turn) * 7 + i, p = turn % 1, from = plate(Math.floor(any(k) * 5), any(k + 1) * TAU), to = [X(Math.floor(any(k + 2) * SLABS)), -0.85, (Math.floor(any(k + 4) * 3) - 1) * 0.85]
        const way = (q: number) => at(from[0] + (to[0] - from[0]) * q, from[1] + (to[1] - from[1]) * q, from[2] + (to[2] - from[2]) * q)
        const a = still ? 0.8 : Math.sin(Math.min(1, p) * Math.PI)
        line([way(still ? 0 : Math.max(0, p * 1.6 - 0.6)), way(still ? 1 : Math.min(1, p * 1.6))], colour(i), a, 1.2)
        dot(way(0), 1.7, colour(i), a * (1 - p)); dot(way(1), 2, colour(i), p > 0.55 ? a : 0)
      }
    }
    const ellipse = (x: number, r: number, from = 0, to = TAU) => Array.from({ length: 33 }, (_, i) => { const a = from + ((to - from) * i) / 32; return at(x, Math.cos(a) * r, Math.sin(a) * r) })

    if (part === "blocks") {
      const sweep = (time * 0.5) % 1.6
      slabs((i, l) => { const wave = on && works.length ? Math.exp(-(((l / SLABS - sweep) * 5) ** 2)) : 0; return [tier(i), on ? Math.min(1, 0.3 + 0.7 * heat(i) + 0.35 * wave) : 0.35, 1 + 0.12 * wave] })
    } else if (part === "heat") {
      // the places that are red now; as an example those in RAM
      const h = on && d.hot ? [d.hot.gpu0, d.hot.gpu1, d.hot.ram] : [0, 0, 1], place = (i: number) => (d.tier.length ? d.tier[Math.floor((i / (SLABS * SIDE * SIDE)) * d.tier.length)] : Math.floor(any(i) * 3)), burns = (i: number) => h[place(i)] ?? 0
      slabs((i) => (burns(i) ? [ink.err, 0.35 + 0.6 * burns(i) * coal(time, any(i))] : [tier(i), 0.22]))
      const from = Array.from({ length: SLABS * SIDE * SIDE }, (_, i) => i).filter(burns)
      for (let n = 0; n < 12 && from.length; n++) {
        const turn = time * 0.45 + n / 12, p = turn % 1, k = Math.floor(turn) * 12 + n, i = from[Math.floor(any(k) * from.length)]
        dot(at(X(Math.floor(i / 9)) + Math.sin(p * 7 + k) * 0.12, (1 - (Math.floor(i / 3) % 3)) * 0.85 + 0.3 + p * 1.5, ((i % 3) - 1) * 0.85), 1.3 * (1 - 0.5 * p), p < 0.4 ? ink.ember : ink.err, Math.min(1, p * 12) * (1 - p))
      }
    } else if (part === "shield") {
      const much = on && d.guard ? d.guard : 1, wave = still ? 0.4 : (time * 0.8) % 1.6
      ghost(0.14); wind(shown.map((s) => ({ ...s, rate: s.rate * 0.5 })))
      for (const end of [-1, 1]) {
        const turn = -end * time * 0.6, cos = Math.cos(turn), sin = Math.sin(turn)
        for (const [x, y] of HEXES) if (Math.hypot(x, y) > opening(much)) line(CORNERS.map(([a, b]) => at(end * 3, ((x + a) * sin + (y + b) * cos) * 1.7, ((x + a) * cos - (y + b) * sin) * 1.7)), ink.warn, (0.35 + 0.65 * Math.exp(-(((1.6 - Math.hypot(x, y) - wave) * 5) ** 2))), 1)
        line(ellipse(end * 3, 1.75), ink.warn, 0.9, 1.6)
      }
    } else if (part === "wind") { ghost(); wind(shown) } else if (part === "rings") {
      ghost(0.1)
      const read = on ? works.filter((s) => s.mode === "read" && !s.system) : shown, write = on ? works.filter((s) => s.mode === "write") : shown
      for (const [x, list, colour, way] of [[-3, read, ink.read, 1], [3, write, ink.ember, 1]] as const) {
        const lit = list.length ? 0.55 + 0.45 * Math.max(...list.map((s) => s.rate)) : 0
        for (let n = 0; n < 3; n++) { const a = time * (0.3 + 0.7 * lit) + (n * TAU) / 3; if (lit) line(ellipse(x, 1.7, a, a + TAU / 3.7), colour, 0.25 * lit, 4); line(ellipse(x, 1.7, a, a + TAU / 3.7), lit ? colour : ink["fg-3"], lit || 0.45, 1.5) }
        for (let i = 0; i < 6 && lit; i++) { const p = (time * 0.7 * way + i / 6) % 1, a = any(i + (x > 0 ? 9 : 0)) * TAU, r = x < 0 ? 1.9 - p * 1.2 : 0.7 + p * 1.1; dot(at(x + (p - 0.5) * 1.6, Math.cos(a) * r, Math.sin(a) * r), 1.2, colour, Math.sin(p * Math.PI) * lit) }
      }
    } else if (part === "table") {
      const held = d.table ? Math.max(0.05, d.table.filled) : 0.4
      bowl((ring) => (ring < 4 && ring / 4 < held ? [ink.ram, 0.75] : [ink["fg-3"], 0.4]))
      ghost()
      const rate = on ? works.reduce((n, s) => n + 1 + 2 * s.rate, 0) : 3
      if (rate) beams((i) => ((d.table?.ssd ?? 0) * 6 > i + 0.5 ? ink.fg : hue(shown[i % shown.length])), Math.min(6, Math.ceil(rate)))
    } else if (part === "copies") {
      const room = on && d.copies ? d.copies.room : 0.6, held = on && d.copies ? d.copies.held : 0.5, use = on ? Math.min(1, (d.copies?.used ?? 0) / 400) : 0.6
      const tiles = Array.from({ length: 110 }, (_, i) => { const x = -3 + (6 * (i + 0.5)) / 110, a = i * 2.4 + time * 0.25, r = 1.95 * Math.sqrt(1 - (x / 3.5) ** 2); return { i, x, y: Math.cos(a) * r, z: Math.sin(a) * r, a } })
      const beat = (time * (0.35 + 0.4 * use)) % 1, skin = (front: boolean) => { for (const t of tiles) if ((near(t.x, t.z) > 0) === front && t.i / 110 < room) {
        const wave = use ? Math.exp(-((t.x - (any(Math.floor(time * (0.35 + 0.4 * use))) - 0.5) * 4) ** 2) * 2) * (1 - beat) : 0, p = at(t.x, t.y, t.z)
        c.globalAlpha = (front ? 0.4 : 0.6) + 0.5 * wave; c.fillStyle = t.i / 110 < held ? ink.ram : ink["fg-3"]; c.fillRect(p[0] - 1.6, p[1] - 1.6, 3.2, 3.2)
      } }
      skin(false); ghost(0.22)
      if (use) { const x = (any(Math.floor(time * (0.35 + 0.4 * use))) - 0.5) * 4; line(ellipse(x, 1.9 - 1.1 * beat), ink.ram, Math.sin(beat * Math.PI) * (0.4 + 0.5 * use), 1.4) }
      skin(true)
    } else if (part === "picks") {
      const own = works.filter((s) => s.keep !== undefined || s.k || s.loras), s = on ? own[0] : undefined, keep = on ? Math.min(1, ...own.map((x) => x.keep ?? 1)) : 0.4, sparks = !on || own.some((x) => x.k), braid = !on || own.some((x) => x.loras)
      slabs((i) => [tier(i), any(i + 40) < keep ? 0.8 : 0.1])
      if (braid) wind([{ mode: "read", rate: 0.6, slot: s?.slot ?? 0 }].slice(0, 1), true)
      if (sparks) {
        const beat = 1.3, turn = Math.floor(time / beat), age = still ? 0.2 : time % beat, l = Math.floor(any(turn) * SLABS)
        const used = Array.from({ length: SIDE * SIDE }, (_, i) => i).sort((p, q) => any(turn * 9 + p) - any(turn * 9 + q)).slice(0, 7).map((i) => at(X(l) - 0.1, 0.85 - 0.85 * Math.floor(i / 3), ((i % 3) - 1) * 0.85))
        arcs(used).forEach(({ from, to, wait }, n) => {
          const since = still ? age : age - wait * JUMP * 1.6, much = glare(since * 0.6), way = zigzag(used[from], used[to], turn * 7 + n * 3 + Math.floor(since * SHAPES * 0.6))
          if (much) { line(way, ink[slotKey(s?.slot ?? 0)], much * 0.5, 3); line(way, ink.fg, much, 1) }
        })
      }
    } else if (part === "benches") {
      ghost(0.12)
      const all = on && d.benches?.length ? d.benches.slice(0, BESIDE.length) : [0, 1, 2].map((i) => ({ id: `${i}`, running: i < 2, busy: i < 2, slot: i, rest: 0.4, ran: 1 })), own = (who: number) => (who > -0.5 ? ink[slotKey(Math.round(who))] : ink["fg-3"])
      boxes ??= createBenches(still, Math.random, BESIDE, BOX)
      boxes.step(still ? 0 : dt, all, SLOT_KEYS.flatMap((_, i) => [i, 0, 0]), [-1, 0, 0], 0, Array.from({ length: SLABS * SIDE * SIDE }, (_, i) => [X(Math.floor(i / 9)), 0.85 - 0.85 * (Math.floor(i / 3) % 3), ((i % 3) - 1) * 0.85]))
      const large = boxes.large(), small = boxes.small(() => true, (p) => -near(p[0], p[2])), wind = boxes.wind(), CORNER = [[-1, -1], [1, -1], [1, 1], [-1, 1]]
      for (let i = 0; i < small.length; i += CUBE) { const [x, y, z, half, who, , , light] = small.subarray(i, i + CUBE); line([at(x - half * 0.4, y, z), at(x + half * 0.4, y, z)], own(who), Math.min(1, 0.15 + light), half * 1.7 * size) }
      for (let i = 0; i < large.length; i += CUBE) {
        const [x, y, z, half, who, , , there, work] = large.subarray(i, i + CUBE), ring = (up: number) => [...CORNER, CORNER[0]].map(([a, b]) => at(x + a * half, y + up * half, z + b * half))
        for (const way of [ring(-1), ring(1), ...CORNER.map(([a, b]) => [at(x + a * half, y - half, z + b * half), at(x + a * half, y + half, z + b * half)])]) line(way, own(who), there * (0.5 + 0.4 * work), 1)
      }
      for (let i = 0; i < wind.length; i += GUST) {
        const g = wind.subarray(i, i + GUST), head = Math.min(1, g[7]), tail = Math.max(0, g[7] - LONG)
        if (head > tail) line(Array.from({ length: 10 }, (_, n) => at(...gustAt(g.subarray(0, 3), g.subarray(4, 7), g[3], tail + (head - tail) * n / 9, time))), own(g[8]), 0.7, 1.1)
      }
    } else if (part === "vectors") {
      const depth = on && d.index ? d.index.depth : 0.6, beat = 2.2, volley = Math.floor(time / beat), age = still ? 0.4 : time % beat, x = (k: number) => -4.6 + (age - any(k) * 0.35) * 16
      const lanes = Array.from({ length: 5 }, (_, i) => { const k = volley * 9 + i, a = ((i + any(k + 5)) / 5) * TAU, r = 1.15 * Math.sqrt(any(k + 7)); return { k, y: Math.cos(a) * r, z: Math.sin(a) * r } })
      slabs((_, l) => { const g = Math.max(...lanes.map((n) => (x(n.k) > X(l) ? Math.exp(-(x(n.k) - X(l)) * 0.35) : 0))); return l / SLABS < depth ? [ink[l < 2 ? "gpu0" : "gpu1"], 0.18 + 0.7 * g] : [ink["fg-3"], 0.14] })
      line(ellipse(3, 1.7), ink["fg-3"], 0.6, 1.2)
      for (const n of lanes) {
        const head = Math.min(3, x(n.k)), tail = Math.max(-4.6, x(n.k) - 6)
        if (head > tail) { line([at(tail, n.y, n.z), at(head, n.y, n.z)], ink.fg, 0.3, 2.4); line([at((tail + head) / 2, n.y, n.z), at(head, n.y, n.z)], ink.fg, 0.95, 1) }
      }
      // the motes of this volley and of the one before
      for (const [v, since] of [[volley, age - 0.65], [volley - 1, age - 0.65 + beat]] as const) for (let i = 0; i < 9 && since > 0; i++) {
        const k = v * 9 + i + 100, a = any(k) * TAU + since * 0.2, r = 1.7 * (0.6 + 0.45 * any(k + 3)) * (1 - 0.6 * Math.exp(-since * 3))
        dot(at(3.1 + any(k + 1) * 0.5, Math.cos(a) * r, Math.sin(a) * r), 0.7 + 0.7 * any(k + 2), ink.fg, Math.max(0, 1 - since / (beat * (0.9 + any(k + 4)))) * 0.95)
      }
    } else {
      const t = on ? d.training : null, part = t?.done ?? 0.6, p = (time * 0.45) % 2, wave = p < 1 ? p : 2 - p
      if (t?.kind === "pack") {
        bowl((ring, n) => (any(ring * 40 + n) < part ? [ink.ok, 0.85] : [ink["fg-3"], 0.4])); ghost(); beams(() => ink.ok, 4)
      } else {
        const coil = (behind: boolean) => { for (const turn of [0, Math.PI]) for (let i = 0; i < 90; i++) {
          const q = i / 90, a = q * TAU * 4 + turn + time * 0.2, x = -2.9 + 5.8 * q, z = Math.sin(a) * 1.75, b = a + (TAU * 4) / 90
          if (near(x, z) < 0 !== behind) continue
          const lit = q < part, glow = Math.exp(-(((q - wave) * 9) ** 2))
          line([at(x, Math.cos(a) * 1.75, z), at(x + 5.8 / 90, Math.cos(b) * 1.75, Math.sin(b) * 1.75)], lit ? ink.ok : ink["fg-3"], Math.min(1, (lit ? 0.6 : 0.3) + glow * 0.6), 1.6 + glow * 1.4)
        } }
        coil(true); slabs((_, l) => { const g = Math.exp(-(((l / (SLABS - 1) - wave) * 4) ** 2)); return [g > 0.3 ? ink.ok : ink["fg-3"], 0.16 + 0.6 * g] }); coil(false)
      }
    }
    c.globalAlpha = 1
  }
  return { draw, theme }
}
