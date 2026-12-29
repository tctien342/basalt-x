/**
 * The engine drawn in 3D from its live readings (WebGL 2, no library). The sampled experts are glass blocks standing apart in
 * a matrix, one square a layer, first layer at the left: the colour is the place an expert lives in; the more it was used lately,
 * the brighter and denser its block. The matrix is a pipe for the wind: strands in the colours of the slots at work are drawn in
 * from the left, run between the blocks and leave at the right; many and broad while a slot reads, fine while it writes, a stray
 * one now and then when nothing runs. A strand always finishes its flight, and all else moves to its new value over a second or
 * so: nothing appears, stops or jumps. The ring at the mouth is lit in the colour of reading while a prompt goes in, the one at the
 * end in the colour of writing while an answer comes out. A slot whose work is held has its strands stand still in the air. The
 * blocks are dark glass that breathes slowly while the engine sleeps; it falls asleep and wakes layer by layer. Without a model they
 * are empty frames, and as it is loaded each block comes down into its own. When the engine is up a light runs through all of it once.
 * Under the pipe stands a bowl of plates, the n-gram table (PLE). While a slot is at work its lookups light up plates in its colour, and each
 * shoots a beam into a block, which flashes. The pace follows the speed; which plate and which block it is, is not measured.
 * Around the blocks turns a thin shell of small tiles, the 2-bit copies of experts: as much of it stands as their memory is part of all experts, and what holds a copy has the
 * colour of RAM. While copies are used, waves leave it: a ripple runs over the skin, a soft front crosses the gap and lights the blocks of its layer. How much is used is
 * measured; the layers are derived (`copyLayers`), and the place on the ring is made up. Without use it only turns.
 * The cubes of glass around the engine are sandboxes (`benches.ts`): one for each conversation whose tools the engine ran in the last five minutes, in the colour of its slot. While a tool runs, the small
 * cubes in it slide from cell to cell, and wind goes to and fro between it and the experts near to it.
 * While search vectors are made and nobody asks (`vectors.ts`), rays of light shoot through all layers in volleys of eight. The blocks they go through light up in the layers that are computed for a vector. At the ring behind
 * the last layer a ray bursts into motes, which float there and go out. A request ends it at once.
 * What is throttled burns (`embers.ts`): the blocks of a card or of the RAM glow red like coal and embers rise from them, and with a hot SSD the bowl is red.
 * While the device guard holds the engine back (`shield.ts`) a web of hexagons spreads from the two rings inwards, until it closes them in full force: strands are braked before them, and where one strikes the cells flare.
 * A slot that may pick a part of the experts only lights that part of the blocks, and what no slot at work may pick draws back into the dark.
 * With `auto` it reads with all of them; then a light goes through the layers and chooses, and again whenever their number changes. Where a
 * token uses as many experts as it needs, lightning (`arcs.ts`) jumps between so many blocks of one layer; the jumps past ten are white and in the last layers only.
 * The wind tells it too: strands the slot may not pick end at the mouth, a word that uses more is a swelling in its strand, and with LoRA
 * adapters a strand is a braid: a thread in the slot's colour and one for each adapter. How many it is comes from the engine, which blocks they are does not.
 *
 * Training has a picture of its own, and the experts, which are not trained, are dark glass in it:
 * - a LoRA: its two small matrices wind around the pipe as a double coil of glass, lit as far as the steps are made. A light runs
 *   forward through the layers and a stronger one back, as in a training step; each layer flashes as it passes. A new step flashes.
 * - a knowledge pack: the bowl stays, and every name it teaches is a plate of it. Rays fly from the plates of the open names into
 *   the blocks, where they become a wave that runs up through them; it comes back down stronger and leaves as rays into the bowl,
 *   which ripples. A learnt name flashes and its plate stays lit; one that opens again goes out. A finished round is a high ripple.
 *   Beside a running engine the wind of the slots and their lookups go on in the same picture.
 */
import { BLUR_FS, COIL_FS, COIL_VS, CUBE_FS, CUBE_VS, GUST_FS, GUST_VS, DART_FS, DART_VS, EMBER_FS, EMBER_VS, SHIELD_FS, SHIELD_VS, FRONT_FS, FRONT_VS, FULL_VS, HAZE_FS, BOLT_FS, BOLT_VS, LINE_FS, LINE_VS, MOTE_FS, MOTE_VS, RAY_FS, RAY_VS, SHELL_FS, SHELL_VS, SLOTS, VEIL_FS, WIND_FS, WIND_VS, ZAP_FS, ZAP_VS, blockFs, blockVs } from "./glsl"
import { BOWL, blocks, LATE, LAYERS, LENGTH, heldPlates, lookups, pass, plates, seats, SIDE, spread, waves, type Training, type V3 } from "./training"
import { arcs, GLOW, JUMP } from "./arcs"
import { AWAY, createBenches, CUBE, FLOOR, GUST, STAND, type Bench } from "./benches"
import { createDarts, DART, DARTS, type Indexed } from "./vectors"
import { coal, createEmbers, deep, EMBER, levels } from "./embers"
import { createShield, opening, SHIELD } from "./shield"
import { createShell, FRONT, TILES, type Copies } from "./shell"
import { toBeat } from "@/components/motion/clock"
import type { Hot } from "@/lib/heat"
import { SLOT_KEYS, SYSTEM_KEY, slotKey, threadKey } from "@/lib/slots"
import { gpuClock } from "@/lib/perf"

export interface Stream { mode: "off" | "read" | "write" | "hold"; /** 0..1, how dense and how fast */ rate: number; /** The slot of the engine's own decisions: its colour, and a beat through the bowl while it decides. */ system?: boolean; /** 0..1, the share of the experts it may pick. */ keep?: number; /** A token uses between `least` and `most` experts, `mean` lately. */ k?: { least: number; most: number; mean?: number | null }; /** How many LoRA adapters it runs with. */ loras?: number }
export interface SceneData {
  tier: readonly number[]; heat: readonly number[]; streams: readonly Stream[]; live: boolean; training: Training | null
  /** The engine sleeps, also for a training: its blocks are dark glass. */
  asleep: boolean
  /** 0..1, how much of the model is in place. */
  filled: number
  /** It is waking; nobody knows how far. */
  waking: boolean
  /** The rows of the n-gram table held in RAM, 0..1 of their room, and the share of the lookups that go to the SSD. Null: the engine does not say. */
  table: { filled: number; ssd: number } | null
  /** The 2-bit copies. Null: there are none. */
  copies: Copies | null
  /** Search vectors that are made now. Null: none, or a request goes before them. */
  index: Indexed | null
  /** What is throttled. Null or left out: nothing. */
  hot?: Hot | null
  /** How strongly the device guard holds the engine back, 0..1. Left out: not at all. */
  guard?: number
  /** The sandboxes of the last minutes. Left out: none. */
  benches?: readonly Bench[]
}
/** The free area of the canvas to centre the picture in, in pixels. `calm`: at half the frames. `dim`: only shines through behind a page that is read, at a third of the frames.
 * `off`: nobody sees it, and nothing is drawn. `snap`: follow at once. */
export interface Layout { x: number; y: number; w: number; h: number; calm: boolean; dim: boolean; off: boolean; snap: boolean; /** The one part that stands out, while the rest draws back. */ spot?: Part | null }
/** What the picture is made of, as `features/overview/explain.tsx` names it. */
export type Part = "blocks" | "wind" | "rings" | "table" | "copies" | "picks" | "vectors" | "training" | "heat" | "shield" | "benches"
export interface Scene { update(d: SceneData): void; theme(): void; /** Another page opens: the picture stands for a moment, so that the page is drawn first. */ yield(): void; destroy(): void }

const STRANDS = 110, BENDS = 24, THICK = 0.36
const PIXELS = 2560 * 1440   // at most so many are drawn; a larger window gets them enlarged
/** Milliseconds between two frames (a little less than they are, so that none is missed), how long the picture stands while a page opens, and how sharp it is behind a page. */
const EVERY = { full: 15, calm: 100 / 3, dim: 50, quiet: 100, off: 500 } as const, YIELD = 160, SOFT = 0.6
const ZAPS = 192, OWN_K = 10, WIDE_FROM = 2 / 3   // jumps of the lightning; how many experts the model itself uses; the share of the layers in front of those that may use more
const BOLTS = 64, BOLT = 10, PLATES = plates().length
const COIL = 240   // pieces of a coil
/** How the camera stands: turned, tilted, how near, and the height it looks at. */
const VIEWS = { engine: STAND, lora: [-0.5, 0.3, 1.08, 0] } as const

/** Four corners a face: corner, normal. `FACES` makes two triangles of them. */
function cube(): Float32Array {
  const v: number[] = []
  for (let axis = 0; axis < 3; axis++) for (const s of [-1, 1]) for (const [a, b] of [[-1, -1], [1, -1], [1, 1], [-1, 1]]) {
    const p = [0, 0, 0], n = [0, 0, 0]
    p[axis] = n[axis] = s; p[(axis + 1) % 3] = a; p[(axis + 2) % 3] = b
    v.push(...p, ...n)
  }
  return new Float32Array(v)
}

const FACES = new Uint16Array(Array.from({ length: 6 }, (_, i) => [0, 1, 2, 0, 2, 3].map((n) => i * 4 + n)).flat())

/** The floor grid, and from `rings` on a slowly turning ring at each end. */
function lines(): { data: Float32Array; rings: number } {
  const v: number[] = []
  const seg = (a: V3, b: V3, s: number) => v.push(...a, s, ...b, s)
  // long lines are cut in pieces, because their fading is worked out at the ends
  for (let i = -20; i <= 20; i += 2) for (let j = -20; j < 20; j += 2) { seg([i, FLOOR, j], [i, FLOOR, j + 2], 0.5); seg([j, FLOOR, i], [j + 2, FLOOR, i], 0.5) }
  const rings = v.length / 4
  for (const x of [-LENGTH / 2 - 1.1, LENGTH / 2 + 1.1]) {
    const r = SIDE * 0.78, at = (a: number, q: number): V3 => [x, Math.cos(a) * q, Math.sin(a) * q], step = Math.PI / 48
    for (let i = 0; i < 96; i++) {
      if (i % 32 < 26) seg(at(i * step, r), at((i + 1) * step, r), -1)
      if (i % 4 === 0) seg(at(i * step, r + 0.14), at(i * step, r + (i % 16 ? 0.26 : 0.42)), -0.8)
      seg(at(i * step, r - 0.2), at((i + 1) * step, r - 0.2), 0.35)
    }
  }
  return { data: new Float32Array(v), rings }
}

export function createScene(canvas: HTMLCanvasElement, layout: () => Layout, still: boolean): Scene | null {
  // opaque, on the page's own colour: on a see-through canvas some systems cut off light that covers nothing
  const gl = canvas.getContext("webgl2", { alpha: false, antialias: true, depth: false, powerPreference: "low-power" })
  if (!gl) return null
  const timing = gpuClock(gl)
  // The browser compiles beside the page where it can: nothing here asks how it went, which would hold the page until it is done. `built` does.
  const beside = gl.getExtension("KHR_parallel_shader_compile"), programs: { p: WebGLProgram; parts: WebGLShader[] }[] = []
  const program = (vs: string, fs: string) => {
    const p = gl.createProgram(), parts: WebGLShader[] = []
    programs.push({ p, parts })
    for (const [kind, src] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]] as const) {
      const s = gl.createShader(kind)!
      gl.shaderSource(s, src); gl.compileShader(s)
      gl.attachShader(p, s); parts.push(s)
    }
    gl.linkProgram(p)
    const at = new Map<string, WebGLUniformLocation | null>()
    return { p, u: (n: string) => { if (!at.has(n)) at.set(n, gl.getUniformLocation(p, n)); return at.get(n)! } }
  }
  type Program = ReturnType<typeof program>
  let stage: "building" | "built" | "broken" = "building"
  /** Whether the programs can draw. With one that cannot there is no picture, and the page goes on. */
  const built = () => {
    if (stage !== "building" || gl.isContextLost()) return stage === "built"
    if (beside && programs.some(({ p }) => !gl.getProgramParameter(p, beside.COMPLETION_STATUS_KHR))) return false
    const bad = programs.find(({ p }) => !gl.getProgramParameter(p, gl.LINK_STATUS))
    if (bad) console.error("the 3D picture is off:", gl.getProgramInfoLog(bad.p), ...bad.parts.map((s) => gl.getShaderInfoLog(s)))
    stage = bad ? "broken" : "built"
    return !bad
  }
  const working = program(blockVs(false), blockFs(false)), moody = program(blockVs(true), blockFs(true)), wind = program(WIND_VS, WIND_FS), line = program(LINE_VS, LINE_FS), coil = program(COIL_VS, COIL_FS), bolt = program(BOLT_VS, BOLT_FS), zap = program(ZAP_VS, ZAP_FS), skin = program(SHELL_VS, SHELL_FS), gap = program(FRONT_VS, FRONT_FS), dart = program(DART_VS, DART_FS), mote = program(MOTE_VS, MOTE_FS), ember = program(EMBER_VS, EMBER_FS)
  const guard = program(SHIELD_VS, SHIELD_FS), glass = program(CUBE_VS, CUBE_FS), gust = program(GUST_VS, GUST_FS), ray = program(RAY_VS, RAY_FS), blur = program(FULL_VS, BLUR_FS), haze = program(FULL_VS, HAZE_FS), veil = program(FULL_VS, VEIL_FS)
  const buffer = (data?: Float32Array) => { const b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b); if (data) gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW); return b }
  const attr = (b: WebGLBuffer | null, loc: number, size: number, each: number, stride = 0, offset = 0) => { gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, size, gl.FLOAT, false, stride, offset); gl.vertexAttribDivisor(loc, each) }
  const vao = (fill: () => void) => { const v = gl.createVertexArray(); gl.bindVertexArray(v); fill(); return v }
  const strip = (pieces: number) => buffer(new Float32Array(Array.from({ length: pieces + 1 }, (_, i) => [-1, i / pieces, 1, i / pieces]).flat()))

  // glass has to be drawn from far to near; seen from the left and above that is the last expert first
  const box = buffer(cube()), blockAt = buffer(), blockState = buffer(), blockOwn = buffer()
  const faces = () => { gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, FACES, gl.STATIC_DRAW) }
  const blockVao = vao(() => { faces(); attr(box, 0, 3, 0, 24); attr(box, 1, 3, 0, 24, 12); attr(blockAt, 2, 3, 1); attr(blockState, 3, 4, 1); attr(blockOwn, 5, 1, 1) })

  let rnd = 7
  const random = () => (rnd = (rnd * 16807) % 2147483647) / 2147483647
  const seeds = new Float32Array(SLOTS * STRANDS * 4), fly = new Float32Array(SLOTS * STRANDS * 3), pace = new Float32Array(SLOTS * STRANDS)
  for (let i = 0; i < SLOTS * STRANDS; i++) {
    // a lane between two rows of blocks, or between two columns
    const gap = (Math.floor(random() * 7) / 6 - 0.5 + (random() - 0.5) * 0.03) * SIDE, free = (random() - 0.5) * SIDE
    seeds.set([Math.floor(i / STRANDS), ...(i % 2 ? [gap, free] : [free, gap]), random()], i * 4)
  }
  // of the strands only those under way are sent, seven numbers each: working out the bends of all of them was a third of a frame
  const flyAt = buffer(), ribbon = strip(BENDS), nameAt = buffer(), going = new Float32Array(SLOTS * STRANDS * 7)
  const windVao = vao(() => { attr(ribbon, 0, 2, 0); attr(flyAt, 1, 4, 1, 28); attr(flyAt, 2, 3, 1, 28, 16) })
  const lineData = lines(), lineVao = vao(() => attr(buffer(lineData.data), 0, 4, 0))
  const coilVao = vao(() => attr(strip(COIL), 0, 2, 0)), emptyVao = vao(() => {})
  const rayVao = vao(() => { attr(ribbon, 0, 2, 0); attr(nameAt, 1, 4, 1, 20); attr(nameAt, 2, 1, 1, 20, 16) })

  // the n-gram table: plates of the same glass as the blocks, and the beams of its lookups: from (3), age, to (3), colour (3)
  // hue and glow by the plate's id, the rest in the order they are drawn: at (3), up (4); colour and strength (4)
  const plateState = new Float32Array(PLATES * 4), platePlace = new Float32Array(PLATES * 7), plateHue = new Float32Array(PLATES * 3), hot = new Float32Array(PLATES), plateLook = buffer(), plateAt = buffer()
  const plateVao = vao(() => { faces(); attr(box, 0, 3, 0, 24); attr(box, 1, 3, 0, 24, 12); attr(plateAt, 2, 3, 1, 28); attr(plateLook, 3, 4, 1); attr(plateAt, 4, 4, 1, 28, 12) })
  const bolts = new Float32Array(BOLTS * BOLT), boltFrom = new Int16Array(BOLTS), boltAt = buffer(), asks = new Float32Array(SLOTS), rings: { r: number; speed: number; strong: number; hue: number[] }[] = [], QUIET = new Float32Array(SLOTS * 2)
  const boltVao = vao(() => { attr(ribbon, 0, 2, 0); attr(boltAt, 1, 4, 1, 40); attr(boltAt, 2, 3, 1, 40, 16); attr(boltAt, 3, 3, 1, 40, 28) })
  let nextBolt = 0, sinceWave = 0, waveSlot = 0
  const zaps = new Float32Array(ZAPS * BOLT), zapTo = new Int32Array(ZAPS), zapAt = buffer(), burst = new Float32Array(SLOTS), keep = new Float32Array(SLOTS * 3).fill(1), air = new Float32Array(SLOTS * 3).map((_, i) => (i % 3 ? 0 : 1.1))
  const zapVao = vao(() => { attr(ribbon, 0, 2, 0); attr(zapAt, 1, 4, 1, 40); attr(zapAt, 2, 3, 1, 40, 16); attr(zapAt, 3, 3, 1, 40, 28) })
  const sent = new Float32Array(Math.max(BOLTS, ZAPS) * BOLT)   // the beams or jumps that are there, as they go to the card
  let nextZap = 0, own: number[] = []   // each block's turn among those a slot keeps

  // the 2-bit copies: the tiles that stand, two triangles each, and the fronts of the waves
  const shell = createShell(random, still), tileAt = buffer(), frontAt = buffer()
  const shellVao = vao(() => {
    attr(tileAt, 0, 3, 0, 16); gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 4, gl.UNSIGNED_BYTE, true, 16, 12)
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array(Array.from({ length: TILES }, (_, i) => [0, 1, 2, 2, 1, 3].map((n) => i * 4 + n)).flat()), gl.STATIC_DRAW)
  })
  const frontVao = vao(() => { attr(ribbon, 0, 2, 0); attr(frontAt, 1, 4, 1) })

  // the search vectors: the rays under way, and their motes
  const darts = createDarts(random, still), square = buffer(new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1])), dartAt = buffer()
  const dartVao = vao(() => { attr(square, 0, 2, 0); attr(dartAt, 1, 4, 1) }), moteVao = vao(() => { attr(square, 0, 2, 0); attr(dartAt, 1, 4, DARTS.motes) })

  // the heat: how red each place is (the cards, the RAM, the table), and the embers that rise
  let burnt: V3 = [1, 0, 0]   // the page's red without the white in it
  const fever = [0, 0, 0, 0], embers = createEmbers(random, still), emberAt = buffer()
  const emberVao = vao(() => { attr(square, 0, 2, 0); attr(emberAt, 1, 4, 1, EMBER * 4); attr(emberAt, 2, 1, 1, EMBER * 4, 16) })

  // the sandboxes around the engine, and their wind
  const benches = createBenches(still, random), cubeAt = buffer(), gustAt = buffer()
  const cubeVao = vao(() => { faces(); attr(box, 0, 3, 0, 24); attr(box, 1, 3, 0, 24, 12); attr(cubeAt, 2, 4, 1, CUBE * 4); attr(cubeAt, 3, 4, 1, CUBE * 4, 16); attr(cubeAt, 4, 1, 1, CUBE * 4, 32) })
  const gustVao = vao(() => { attr(ribbon, 0, 2, 0); attr(gustAt, 1, 4, 1, GUST * 4); attr(gustAt, 2, 4, 1, GUST * 4, 16); attr(gustAt, 3, 4, 1, GUST * 4, 32) })
  // the device guard: its wall, and what strikes it
  const shield = createShield(still), struck = new Float32Array(SHIELD.hits * 4), shieldVao = vao(() => attr(square, 0, 2, 0))

  // the haze: what shines is drawn small, blurred twice and laid over the picture. Two sheets of a quarter, two of an eighth
  const sheets = Array.from({ length: 4 }, () => ({ tex: gl.createTexture(), to: gl.createFramebuffer(), w: 0, h: 0 }))
  const resize = (w: number, h: number) => sheets.forEach((s, i) => {
    s.w = Math.max(1, w >> (i < 2 ? 2 : 3)); s.h = Math.max(1, h >> (i < 2 ? 2 : 3))
    gl.bindTexture(gl.TEXTURE_2D, s.tex); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, s.w, s.h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null)
    for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v)
    gl.bindFramebuffer(gl.FRAMEBUFFER, s.to); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, s.tex, 0)
  })

  let data: SceneData = { tier: [], heat: [], streams: [], live: false, training: null, asleep: false, filled: 1, waking: false, table: null, copies: null, index: null }, count = 0, state = new Float32Array(0), glowing = state, side = 1, at: V3[] = []
  let colours: Record<string, V3> = {}, light = false, hues: number[] = [], threads: number[] = [], beat = 0
  const pulse = new Float32Array(SLOTS * 2), due = new Float32Array(SLOTS), pick = new Uint16Array(SLOTS), flow = new Float32Array(SLOTS).fill(1)
  const mouth = [0, 0], turns = [0, 0]   // the rings where prompts go in and answers come out: how lit, how far turned
  let full = -1, sweep: V3 = [0, 0, 26], ready = -1   // how much is in place, the light that goes along, since when it is up
  let place: Layout | null = null, calmSince = 0, workedAt = 0, every: number = EVERY.full, off = false, held = 0, spin = 0.12, stand: number[] = [...VIEWS.engine]
  let live = still ? 1 : 0, turn = 0, raf = 0, timer: ReturnType<typeof setTimeout> | undefined, last = 0, time = 40
  // training: how visible it is, the coil, the names in the bowl; how far wound up; how far done; the time in its pass; its last flash
  let spot: Part | null = null, veiled = 0
  let shown = 0, dim = 0, coiled = 0, tabled = 0, wound = 0, done = 0, clock = 0, strength = 0, flash = 0, hold = 0, learn: V3 | null = null, kept: Training | null = null
  let names = new Float32Array(0), nameKey = "", seat: number[] = [], before = 0   // five numbers a name: its plate (3), how learnt, its own; which plate; the height of the light a frame ago
  const nameOf = new Int16Array(PLATES).fill(-1)   // the name of each plate
  let yaw = 0, pitch = 0, toYaw = 0, toPitch = 0

  const paint = () => { threads = Array.from({ length: SLOTS }, (_, i) => [0, 1, 2].flatMap((n) => colours[threadKey(i, n)] ?? [0, 0, 0])).flat(); hues = Array.from({ length: SLOTS }, (_, i) => colours[slotKey(i, data.streams[i]?.system)] ?? [0, 0, 0]).flat() }
  const theme = () => {
    const c = document.createElement("canvas").getContext("2d", { willReadFrequently: true })!, css = getComputedStyle(canvas)
    c.canvas.width = c.canvas.height = 1
    colours = Object.fromEntries([...SLOT_KEYS, SYSTEM_KEY, "gpu0", "gpu1", "ram", "err", "ok", "warn", "read", "ember", "fg", "fg-2", "fg-3", "bg"].map((n) => {
      c.fillStyle = css.getPropertyValue(`--${n}`); c.fillRect(0, 0, 1, 1)
      const [r, g, b] = c.getImageData(0, 0, 1, 1).data
      return [n, [r / 255, g / 255, b / 255] as V3]
    }))
    paint()
    burnt = deep(colours.err)
    state.fill(-1); learn = null   // take the new colours at once
    light = css.colorScheme.includes("light")
    if (still) draw(performance.now())
  }

  /** The training on its way to what the data says. Returns where its light is. */
  function train(dt: number, toward: (speed: number) => number) {
    const now = data.live ? data.training : null, t = now ?? kept, ended = !!t && (t.mode === "done" || t.mode === "failed" || t.mode === "stopped"), slow = toward(1.3)
    shown += ((now ? (t!.mode === "failed" || t!.mode === "stopped" ? 0.45 : 1) : 0) - shown) * toward(now && !ended ? 4 : 1.1)
    if (!now && shown < 0.01) { shown = wound = done = clock = coiled = tabled = 0; kept = null }
    coiled = t?.kind === "lora" ? shown : coiled * (1 - slow); tabled = t?.kind === "pack" ? shown : tabled * (1 - slow)
    const want = colours[t?.mode === "failed" ? "err" : t?.mode === "stopped" ? "fg-3" : "ok"]
    learn = learn ? learn.map((c, i) => c + (want[i] - c) * slow) as V3 : [...want]
    if (now) {
      wound = still ? 1.06 : Math.min(1.06, wound + dt * 0.36)
      if (wound > 1.05) { done += ((now.mode === "done" ? 1 : now.done) - done) * slow; if (!still) clock += dt }
    }
    const to = data.asleep ? 1 : 0
    dim = still || full < 0 ? to : dim + Math.sign(to - dim) * Math.min(Math.abs(to - dim), dt / 2.4)
    flash = Math.max(0, flash - dt / 1.6)
    hold += ((t?.mode === "rest" ? 0.6 + 0.4 * Math.sin(time * 1.3) : 0) - hold) * toward(3)
    for (let i = 0; t?.kind === "pack" && i < names.length / 5; i++) {
      const k = i * 5 + 3, to = t.names[i]?.learnt ? 1 : 0
      if (to && names[k] < 0.02 && wound > 1.05 && !still) { hot[seat[i]] = 1.4; plateHue.set(learn, seat[i] * 3) }   // it was open until now
      if (wound > 0.6) names[k] = still ? to : names[k] + (to - names[k]) * toward(to ? 5 : 1.5)
    }
    const p = pass(t?.kind ?? "lora", !now || still || wound < 1.05 ? "rest" : now.mode, clock)
    strength += (p.strength - strength) * toward(p.strength ? 9 : 5)
    // the rays strike the bowl: it ripples from its middle
    if (t?.kind === "pack" && p.way < 0 && before > 0.3 && p.lift <= 0.3) rings.push({ r: BOWL.hole - 0.1, speed: 0.6, strong: 0.45, hue: [...learn] })
    before = p.way < 0 ? p.lift : 0
    return p
  }

  /** The lookups of the slots at work: how old their beams are, which plates still glow. */
  function look(dt: number, light: { lift: number; way: number }) {
    const held = data.table ? heldPlates(data.table.filled) : 0
    const ask = (slot: number, age: number) => {
      if (!count) return
      // what is held in RAM is asked of the plates that stand for it; what the SSD has to read comes from the dark ones, in white
      const ssd = data.table !== null && (held === 0 || random() < data.table.ssd)
      const k = !data.table ? Math.floor(random() * PLATES) : ssd ? held + Math.floor(random() * (PLATES - held)) : Math.floor(random() * held), hue = ssd ? [...colours.fg] : hues.slice(slot * 3, slot * 3 + 3), b = Math.floor(random() * count)
      hot[k] = 1; plateHue.set(hue, k * 3)
      boltFrom[nextBolt] = k; bolts.set([0, 0, 0, age, ...at[b], ...hue], nextBolt * BOLT)
      nextBolt = (nextBolt + 1) % BOLTS
      // the block it strikes flashes, and goes back to its own colour as to any new one
      state.set([...hue.map((v) => v + (1 - v) * 0.35), 1.6], (count - 1 - b) * 4)
    }
    if (still) { hot.fill(0); bolts.fill(0); nextBolt = 0 }
    let asked = 0
    for (let i = 0; i < BOLTS; i++) { const k = i * BOLT + 3; if (bolts[k]) { bolts[k] += dt * 2.6; if (bolts[k] >= 1) bolts[k] = 0 } }
    for (let i = 0; i < SLOTS; i++) {
      const s = data.streams[i], many = data.live && s ? lookups(s.mode, s.rate) : 0
      asked += many
      if (still) { for (let n = 0; n < many / 2; n++) ask(i, 0.15 + 0.3 * random()); continue }
      asks[i] = many ? Math.min(3, asks[i] + dt * many * (0.6 + 0.8 * random())) : 0
      for (; asks[i] >= 1; asks[i]--) if (!bolts[nextBolt * BOLT + 3]) ask(i, 0.001)
    }
    const rest = colours["fg-3"], wave = waves(asked)
    // a decision is one quick beat after another, faster and brighter than the wave of an answer
    const judge = data.live && data.streams.some((s) => s.system && s.mode === "read")
    if (judge && !still && (beat -= dt) <= 0) { beat = 0.55; rings.push({ r: BOWL.hole - 0.1, speed: 1.5, strong: 0.95, hue: [...colours[SYSTEM_KEY]] }) }
    if (!judge) beat = 0
    // a wave has the colour of a slot at work, each in its turn
    if (!still && data.live && (sinceWave += dt) >= wave.every) {
      sinceWave = 0
      for (let n = 0; n < SLOTS; n++) { waveSlot = (waveSlot + 1) % SLOTS; const s = data.streams[waveSlot]; if (s && lookups(s.mode, s.rate)) break }
      rings.push({ r: BOWL.hole - 0.1, speed: wave.speed, strong: wave.strong, hue: asked ? [...hues.slice(waveSlot * 3, waveSlot * 3 + 3)] : [...rest] })
    }
    for (const w of rings) w.r += dt * w.speed
    while (rings[0]?.r > 1.2) rings.shift()
    // the bowl goes round, and a beam stays on its plate
    const now = plates(time), where = new Array<V3>(PLATES)
    now.forEach(({ id, at: spot, up, r, arm }, k) => {
      let lift = 0, crest = rings[0]
      for (const w of rings) { const v = w.strong * Math.exp(-(((r - w.r) / 0.075) ** 2)); if (v > lift) { lift = v; crest = w } }
      spot[1] += lift * 0.42; where[id] = spot; platePlace.set(spot, k * 7); platePlace.set(up, k * 7 + 3)
      hot[id] *= Math.exp(-dt * 2.4)
      for (let n = 0; n < 3; n++) { const own = id < held ? rest[n] + (colours.ram[n] - rest[n]) * 0.6 : rest[n], base = own + (crest ? (crest.hue[n] - own) * Math.min(1, lift * 1.9) : 0); plateState[k * 4 + n] = base + (plateHue[id * 3 + n] - base) * Math.min(1, hot[id] * 1.6) }
      // the plate of a name has the training's colour: a faint light while it is open, a full one once it is learnt, and more when its ray leaves or comes back
      const i = nameOf[id], own = i < 0 ? 0 : names[i * 5 + 3], late = (light.lift - (light.way < 0 ? -1 : 1) * (i < 0 ? 0 : names[i * 5 + 4]) * LATE) / 0.16
      const name = i < 0 ? 0 : tabled * Math.min(1, wound) * (0.3 + 0.65 * own + 0.2 * hold + (1 - own) * strength * Math.exp(-late * late) * 0.9)
      if (name > 0.01) for (let n = 0; n < 3; n++) plateState[k * 4 + n] += (learn![n] - plateState[k * 4 + n]) * Math.min(1, name * 2.4)
      if (fever[3] > 0.01) for (let n = 0; n < 3; n++) plateState[k * 4 + n] += (burnt[n] - plateState[k * 4 + n]) * fever[3]
      plateState[k * 4 + 3] = Math.max(name, fever[3] * 0.6 * coal(time, (id * 0.618) % 1), (!data.table ? 0.06 + 0.3 * arm : id < held ? 0.14 + 0.34 * arm : 0.03 + 0.1 * arm) + lift * 0.8, hot[id])
    })
    boltFrom.forEach((id, i) => bolts.set(where[id], i * BOLT))
    seat.forEach((id, i) => names.set(where[id], i * 5))
  }

  /** The blocks as they are, and over that the light of the waves from the 2-bit copies. */
  function lit(): Float32Array {
    glowing.set(state)
    // coal: what is throttled is red whatever else its blocks show, and brighter than its use
    const worst = Math.max(fever[0], fever[1], fever[2])
    for (let b = 0; b < count && worst > 0.01; b++) {
      const burns = data.tier[b] > 2 ? 0 : fever[data.tier[b]] ?? 0, k = (count - 1 - b) * 4
      if (burns < 0.01) { glowing[k + 3] *= 1 - 0.55 * worst; continue }   // the others draw back, so that it is seen at once
      const glow = coal(still ? 0 : time, own[b] ?? 0)
      for (let n = 0; n < 3; n++) glowing[k + n] += (burnt[n] - glowing[k + n]) * Math.min(1, burns * 1.4)
      glowing[k + 3] = Math.max(glowing[k + 3], burns * (0.5 + 1.1 * glow))
    }
    shell.light(at, side * side, (b, much) => {
      const k = (count - 1 - b) * 4
      for (let n = 0; n < 3; n++) glowing[k + n] += (colours.ram[n] - glowing[k + n]) * much
      glowing[k + 3] += (1.25 - glowing[k + 3]) * much
    })
    // the rays light a block in the colour of its own card, for a moment nearly white where they go through
    darts.light(at, side * side, (b, much) => {
      const k = (count - 1 - b) * 4
      for (let n = 0; n < 3; n++) glowing[k + n] += (1 - glowing[k + n]) * much ** 2 * (light ? 0 : 0.3)
      glowing[k + 3] += Math.max(0, (light ? 1.2 : 1.15) - glowing[k + 3]) * much
    })
    return glowing
  }

  /** What each slot may pick: a new number goes through the layers behind a light. */
  function choose(dt: number) {
    const soon = still ? 1 : 1 - Math.exp(-dt * 1.6)
    for (let i = 0; i < SLOTS; i++) {
      const s = data.streams[i], k = i * 3, to = s && s.mode !== "off" ? s.keep ?? (s.mode === "hold" ? keep[k + 1] : 1) : keep[k + 1]
      keep[k + 2] = Math.min(2, keep[k + 2] + dt * 0.95)
      if (still || pulse[i * 2 + 1] < 0.02) { keep[k] = keep[k + 1] = to; keep[k + 2] = 2 }   // nobody sees it: it is simply so
      else if (Math.abs(to - keep[k + 1]) > 0.004 && keep[k + 2] > 1.15) { keep[k] = keep[k + 1]; keep[k + 1] = to; keep[k + 2] = -0.1 }
      // a slot that has ended keeps the look of its last strands
      if (s && s.mode !== "off") [keep[k + 1] > 0.999 ? 1.1 : keep[k + 1], s.k ? 1 : 0, Math.min(3, s.loras ?? 0)].forEach((v, n) => { air[k + n] += (v - air[k + n]) * soon })
    }
  }
  /** Tokens that use as many experts as they need, one at a time: lightning that jumps from one to the next inside a layer. */
  function storm(dt: number) {
    const shine = (b: number, c: ArrayLike<number>) => state.set([...Array.from(c, (v) => v + (1 - v) * 0.12), 1.15], (count - 1 - b) * 4)
    if (still) { zaps.fill(0); nextZap = 0 }
    for (let i = 0; i < ZAPS; i++) {
      const k = i * BOLT, was = zaps[k + 3], age = was + dt
      if (!was) continue
      if (was < 0 && age >= 0 && zapTo[i] < count) shine(zapTo[i], zaps.subarray(k + 7, k + 10))
      zaps[k + 3] = age >= GLOW ? 0 : age || 1e-4
    }
    const each = side * side, layers = Math.floor(count / each)
    for (let i = 0; i < SLOTS; i++) {
      const s = data.streams[i], f = data.live && s?.mode === "write" ? s.k : undefined
      if (!f || !layers) { burst[i] = 0; continue }
      burst[i] = still ? 1 : burst[i] + dt * (1 + 1.6 * s!.rate)
      for (; burst[i] >= 1; burst[i]--) {
        const layer = Math.floor(random() * layers), wide = layer / layers >= WIDE_FROM, top = wide ? f.most : Math.min(f.most, OWN_K)
        // around the mean it tells, or anywhere between the bounds when it tells none
        const many = Math.round(Math.max(f.least, Math.min(top, f.mean ? f.mean + (random() + random() - 1) * 3 + (wide ? 1.5 : -0.5) : f.least + random() * (top - f.least))))
        const mine = Array.from({ length: each }, (_, n) => layer * each + n).filter((b) => (own[b] + i * 0.618) % 1 < keep[i * 3 + 1]), hue = hues.slice(i * 3, i * 3 + 3)
        const used = Array.from({ length: Math.min(many, mine.length) }, () => mine.splice(Math.floor(random() * mine.length), 1)[0])
        if (used.length) shine(used[0], hue)
        arcs(used.map((b) => at[b])).forEach(({ from, to, wait }, n) => {
          const c = n + 1 < OWN_K ? hue : colours.fg
          zaps.set([...at[used[from]], still ? 0.1 : -wait * JUMP - 1e-4, ...at[used[to]], ...c], nextZap * BOLT); zapTo[nextZap] = used[to]
          if (still) shine(used[to], c)
          nextZap = (nextZap + 1) % ZAPS
        })
      }
    }
  }

  function draw(now: number) {
    if (!built()) { if (still && stage === "building") { cancelAnimationFrame(raf); raf = requestAnimationFrame(draw) } return }
    const dt = Math.min(0.25, (now - last) / 1000 || 0), to = layout()   // a slow card draws fewer frames, not a slower picture
    last = now; off = to.off
    if (off) return
    if (!to.calm && !to.dim) calmSince = 0
    else calmSince ||= now
    // while nobody asks and nothing goes on it hardly moves: half the frames do
    if (from || data.streams.some((s) => s.mode !== "off") || data.index || data.training || benches.working || data.waking || data.live && Math.abs(full - data.filled) > 0.001) workedAt = now
    const rests = now - workedAt > 2500, behind = !still && to.dim && calmSince > 0 && now - calmSince > 800   // it is dim once it has faded
    every = still ? EVERY.full : behind ? (rests ? EVERY.quiet : EVERY.dim) : calmSince || rests ? EVERY.calm : EVERY.full
    const w = canvas.clientWidth, h = canvas.clientHeight, dpr = Math.min(1.5, devicePixelRatio || 1, Math.sqrt(PIXELS / (w * h || 1))) * (behind ? SOFT : 1)
    if (!w || !h || !gl) return
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) { canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr); resize(canvas.width, canvas.height) }
    const toward = (speed: number) => (still ? 1 : 1 - Math.exp(-dt * speed)), slow = toward(1.3), quick = toward(6)
    const was: Layout = !place || to.snap || still ? to : place
    place = { ...to, x: was.x + (to.x - was.x) * quick, y: was.y + (to.y - was.y) * quick, w: was.w + (to.w - was.w) * quick, h: was.h + (to.h - was.h) * quick }
    time += dt
    live += ((data.live ? 1 : 0) - live) * slow
    yaw += (toYaw - yaw) * toward(3.5); pitch += (toPitch - pitch) * toward(3.5)
    const p = train(dt, toward), learnt = learn!, busy = data.training?.mode === "learn" || data.training?.mode === "test"
    spin += (0.12 + 0.5 * Math.max(busy ? 0.35 : 0, ...data.streams.map((s) => (s.mode === "off" ? 0 : s.rate))) - spin) * slow
    turn += dt * spin
    full = !count ? -1 : full < 0 || still ? data.filled : full + (data.filled - full) * slow
    if (data.filled === 1 && full > 0.999) full = 1
    // the light that goes along: at the front while it loads, through all layers again and again while it wakes, and once when it is up
    const loads = data.filled < 1 && full > 0.004, busyNow = loads || data.waking
    if (busyNow) ready = 0
    else if (ready >= 0 && full === 1) ready = ready + dt > 1.5 ? -1 : ready + dt
    const run: V3 = still ? [0, 0, 26] : data.waking ? [((time * 0.55) % 1) * 1.5 - 0.25, 0.85, 14] : loads ? [full * 1.09, 0.9, 26] : ready > 0 ? [ready * 1.1 - 0.2, 1, 9] : [sweep[0], 0, 26]
    sweep = [run[0], sweep[1] + (run[1] - sweep[1]) * toward(7), run[2]]
    for (const [i, mode] of (["read", "write"] as const).entries()) {
      const to = Math.max(0, ...data.streams.map((s) => (s.mode === mode ? 0.55 + 0.45 * s.rate : 0)))
      mouth[i] += (to - mouth[i]) * toward(2)
      turns[i] += dt * (spin + 0.9 * mouth[i] + 0.8 * shield.show)
    }

    // the camera sways around the slabs; their size follows the free area
    const view = VIEWS[data.training?.kind === "lora" ? "lora" : "engine"]
    stand = stand.map((v, i) => v + (view[i] - v) * slow)
    const y = stand[0] + yaw + (still ? 0 : Math.sin(now / 9000) * 0.1), tilt = stand[1] + pitch + (still ? 0 : Math.sin(now / 13000) * 0.03), D = AWAY
    const eye: V3 = [Math.sin(y) * Math.cos(tilt) * D, Math.sin(tilt) * D + stand[3], Math.cos(y) * Math.cos(tilt) * D]
    const fwd: V3 = [-eye[0] / D, -(eye[1] - stand[3]) / D, -eye[2] / D], right: V3 = [Math.cos(y), 0, -Math.sin(y)]
    const up: V3 = [right[1] * fwd[2] - right[2] * fwd[1], right[2] * fwd[0] - right[0] * fwd[2], right[0] * fwd[1] - right[1] * fwd[0]]
    const focal = D * Math.min(place.w / 13.5, place.h / 9.2) * stand[2]

    for (let i = 0; i < SLOTS; i++) {
      const s = data.streams[i], on = !!s && s.mode !== "off" && s.mode !== "hold", read = s?.mode === "read", hold = s?.mode === "hold"
      flow[i] += ((hold ? 0 : 1) - flow[i]) * toward(2.2)
      pulse[i * 2] = (pulse[i * 2] + dt * 0.16) % 100
      pulse[i * 2 + 1] += ((on ? 0.45 + 0.55 * s.rate : hold ? 0.22 : 0) - pulse[i * 2 + 1]) * slow
      // how many strands should be under way, and so how often one sets off
      const many = on ? STRANDS * (read ? 0.6 + 0.4 * s.rate : 0.35 + 0.4 * s.rate) : s && !hold && data.live && full > 0.99 && !data.index ? 1.5 : 0, speed = read ? 0.27 : on ? 0.2 : 0.13
      due[i] = Math.min(6, due[i] + dt * many * speed)
      for (let n = 0; n < STRANDS; n++) {
        const k = i * STRANDS + n, f = k * 3
        if (still) { fly.set([seeds[k * 4 + 3] * 1.1, n < many ? 0.12 : 0, 1], f); continue }
        if (!fly[f + 1]) continue
        const was = fly[f]
        fly[f] += dt * pace[k] * flow[i] * shield.brake(was)
        SHIELD.at.forEach((at, end) => { if (was < at && fly[f] >= at) shield.hit(seeds[k * 4 + 1], seeds[k * 4 + 2], i, end) })
        if (fly[f] - fly[f + 1] > 1) fly[f + 1] = 0
      }
      for (; due[i] >= 1 && !still; due[i]--) {
        // the next free strand, in turn, so that the same lanes do not repeat
        let n = 0
        while (n < STRANDS && fly[(i * STRANDS + ((pick[i] + n) % STRANDS)) * 3 + 1]) n++
        if (n === STRANDS) break
        const k = i * STRANDS + ((pick[i] + n) % STRANDS), g = random()
        pick[i] = (pick[i] + n + 1) % STRANDS
        fly.set([0, (read ? 0.17 : 0.12) * (0.6 + 0.8 * g), (read ? 1.25 : 0.85) * (0.45 + 1.1 * g * g)], k * 3)
        pace[k] = speed * (0.8 + 0.4 * random())
      }
    }
    const tiers = [colours.gpu0, colours.gpu1, colours.ram, colours.err]
    for (let i = 0; i < count; i++) {
      const k = (count - 1 - i) * 4, c = tiers[data.tier[i]] ?? colours["fg-3"], fresh = state[k] < 0
      for (let n = 0; n < 3; n++) state[k + n] = fresh ? c[n] : state[k + n] + (c[n] - state[k + n]) * slow
      state[k + 3] = Math.max(0, state[k + 3]) + ((data.heat[i] ?? 0) - Math.max(0, state[k + 3])) * slow
    }
    const burning = data.live ? data.hot : null
    for (const [n, to] of [...levels(burning), burning?.table ?? 0].entries()) fever[n] += (to - fever[n]) * slow
    embers.step(dt, data.tier, fever.slice(0, 3))
    benches.step(dt, data.live ? data.benches ?? [] : [], hues, colours["fg-2"] ?? colours.fg, dim, at, (b, hue) => state.set([...hue.map((v) => v + (1 - v) * 0.25), 1.2], (count - 1 - b) * 4))
    shield.step(dt, data.live && !data.asleep ? data.guard ?? 0 : 0)
    choose(dt)
    look(dt, p)
    storm(dt)
    const asks = data.streams.some((s) => s.mode !== "off")
    darts.step(dt, data.live && !data.asleep && !asks && !shown ? data.index : null, asks, toward)
    shell.step(dt, data.copies, data.live && !data.asleep, dim, toward)
    gl.bindBuffer(gl.ARRAY_BUFFER, blockState); gl.bufferData(gl.ARRAY_BUFFER, lit(), gl.DYNAMIC_DRAW)
    gl.bindBuffer(gl.ARRAY_BUFFER, nameAt); gl.bufferData(gl.ARRAY_BUFFER, names, gl.DYNAMIC_DRAW)

    const cx = place.x + place.w / 2, cy = place.y + place.h / 2, half = (SIDE / side / 2) * 0.64
    // the wave of a pack is in the blocks only: below them its light is rays
    const pack = tabled > coiled, band = [-SIDE / 2, SIDE / 2, pack ? 1 : 0], inside = pack ? Math.min(1, Math.max(0, (p.lift - 0.7) / 0.3)) : 1
    let hazy = 0   // 1: drawing for the haze
    const bind = (g: Program) => {
      gl.useProgram(g.p)
      gl.uniform3fv(g.u("uEye"), eye); gl.uniform3fv(g.u("uRight"), right); gl.uniform3fv(g.u("uUp"), up); gl.uniform3fv(g.u("uFwd"), fwd)
      gl.uniform2f(g.u("uCentre"), cx, cy); gl.uniform2f(g.u("uSize"), w, h); gl.uniform1f(g.u("uFocal"), focal)
      gl.uniform1f(g.u("uLight"), light ? 1 : 0); gl.uniform2fv(g.u("uSlot"), pulse); gl.uniform3fv(g.u("uKeep"), keep); gl.uniform3fv(g.u("uHue"), hues)
      gl.uniform3f(g.u("uPass"), p.at, strength * inside, p.way); gl.uniform3fv(g.u("uLearn"), learnt); gl.uniform3fv(g.u("uBand"), band)
      gl.uniform1f(g.u("uGlow"), hazy)
    }
    // light on dark adds up; on a light page it covers
    const glow = () => gl.blendFunc(gl.ONE, light ? gl.ONE_MINUS_SRC_ALPHA : gl.ONE), cover = () => gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA)
    /** The program of the blocks, for what is drawn `as` them. The waves of the slots and of the training are the pipe's alone. */
    const bindBlock = (as: "block" | "plate") => {
      const moods = dim > 0.001 || full < 0.996 || sweep[1] > 0.004, block = moods ? moody : working
      bind(block)
      gl.uniform1f(block.u("uLive"), live); gl.uniform1f(block.u("uBowl"), as === "plate" ? 1 : 0)
      if (as !== "block") { gl.uniform2fv(block.u("uSlot"), QUIET); gl.uniform3f(block.u("uPass"), 0, 0, 1) }
      if (moods) {
        gl.uniform1f(block.u("uDim"), as === "plate" ? dim * (1 - tabled) : dim); gl.uniform1f(block.u("uBreath"), still ? 1 : 0.86 + 0.14 * Math.sin(time * 0.9)); gl.uniform1f(block.u("uFull"), full); gl.uniform3fv(block.u("uFront"), ready > 0 ? colours.ok : colours.read); gl.uniform3fv(block.u("uSweep"), sweep)
      }
      return block
    }
    const drawBlocks = (table = false) => {
      if (!count && !table) return
      const block = bindBlock(table ? "plate" : "block")
      gl.uniform3f(block.u("uHalf"), THICK / 2, half, half)
      if (table) {
        // for a LoRA, which has nothing to do with the table, the plates shrink away
        const size = 1 - Math.min(1, coiled * 1.2)
        gl.uniform3f(block.u("uHalf"), 0.16 * size, 0.04 * size, 0.142 * size)
        gl.bindBuffer(gl.ARRAY_BUFFER, plateLook); gl.bufferData(gl.ARRAY_BUFFER, plateState, gl.DYNAMIC_DRAW)
        gl.bindBuffer(gl.ARRAY_BUFFER, plateAt); gl.bufferData(gl.ARRAY_BUFFER, platePlace, gl.DYNAMIC_DRAW)
        gl.bindVertexArray(plateVao); gl.drawElementsInstanced(gl.TRIANGLES, 36, gl.UNSIGNED_SHORT, 0, PLATES)
        return
      }
      gl.bindVertexArray(blockVao)
      gl.drawElementsInstanced(gl.TRIANGLES, 36, gl.UNSIGNED_SHORT, 0, count)
    }
    // for a LoRA, whose coil is there, the shell of 2-bit copies goes
    const shows = 1 - Math.min(1, coiled * 1.4), tiles = shell.paint({ eye, ram: colours.ram, rest: colours["fg-3"], front: ready > 0 ? colours.ok : colours.read, day: light, dim: dim * (still ? 1 : 0.86 + 0.14 * Math.sin(time * 0.9)), full, sweep, live, show: shows })
    if (tiles.far + tiles.near) { gl.bindBuffer(gl.ARRAY_BUFFER, tileAt); gl.bufferData(gl.ARRAY_BUFFER, shell.corners, gl.DYNAMIC_DRAW) }
    /** The half of the shell behind the blocks or before them, and the waves between it and the blocks. */
    const drawShell = (before: boolean) => {
      const many = before ? tiles.near : tiles.far, fronts = shell.fronts(eye, before)
      const skinned = () => { if (!many) return; bind(skin); gl.bindVertexArray(shellVao); gl.drawElements(gl.TRIANGLES, many * 6, gl.UNSIGNED_SHORT, before ? (TILES - many) * 12 : 0) }
      if (!before) skinned()
      if (fronts.length && shows > 0) {
        bind(gap)
        // over the blocks it is weaker, most on the dark page, where light adds up
        gl.uniform1f(gap.u("uShow"), shows * live * (!before ? 1 : light ? 0.65 : 0.34)); gl.uniform3fv(gap.u("uRam"), colours.ram)
        gl.bindBuffer(gl.ARRAY_BUFFER, frontAt); gl.bufferData(gl.ARRAY_BUFFER, fronts, gl.DYNAMIC_DRAW); gl.bindVertexArray(frontVao)
        for (const curtain of [0, 1]) { gl.uniform1f(gap.u("uCurtain"), curtain); gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, (BENDS + 1) * 2, fronts.length / FRONT) }
      }
      if (before) skinned()
    }
    /** The half of the coil behind the blocks (1), in front of them (-1), or all of it (0). */
    const drawCoil = (face: number) => {
      if (coiled < 0.01) return
      bind(coil)
      gl.uniform1f(coil.u("uWound"), wound); gl.uniform1f(coil.u("uDone"), done); gl.uniform1f(coil.u("uShow"), coiled * (1 - 0.35 * hold)); gl.uniform1f(coil.u("uSpin"), turn); gl.uniform1f(coil.u("uFace"), face)
      gl.uniform1f(coil.u("uFlash"), flash); gl.uniform1f(coil.u("uTube"), 0.062)
      gl.bindVertexArray(coilVao); gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, (COIL + 1) * 2, 2 + LAYERS)
    }
    /** The rays between the bowl and the blocks. */
    const drawRays = () => {
      if (tabled < 0.01 || strength < 0.004 || !names.length) return
      // the light of many rays adds up: each is fainter, so that hundreds do not burn to one white spot
      let open = 1
      for (let i = 3; i < names.length; i += 5) open += 1 - names[i]
      bind(ray)
      gl.uniform3f(ray.u("uBeat"), p.lift, strength, p.way); gl.uniform1f(ray.u("uShow"), tabled * Math.min(1, (70 / open) ** 0.7)); gl.uniform1f(ray.u("uWidth"), light ? 1.5 : 1.7)
      gl.bindVertexArray(rayVao); gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, (BENDS + 1) * 2, names.length / 5)
    }

    /** The rays of the search vectors, and the motes they leave at the ring where answers come out. */
    const drawDarts = (what: "rays" | "motes") => {
      const all = darts.show < 0.01 ? null : darts.darts()
      if (!all?.length) return
      const g = what === "rays" ? dart : mote
      bind(g); gl.uniform1f(g.u("uShow"), darts.show * live); gl.uniform3fv(g.u("uPaper"), colours.fg)
      gl.uniform3fv(g.u("uCard0"), colours.gpu0); gl.uniform3fv(g.u("uCard1"), colours.gpu1)
      if (what === "rays") gl.uniform1f(g.u("uWidth"), 1.9)
      gl.bindBuffer(gl.ARRAY_BUFFER, dartAt); gl.bufferData(gl.ARRAY_BUFFER, all, gl.DYNAMIC_DRAW)
      gl.bindVertexArray(what === "rays" ? dartVao : moteVao); gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, (all.length / DART) * (what === "rays" ? 1 : DARTS.motes))
    }
    /** The embers that rise from what is throttled. */
    const drawEmbers = () => {
      const all = embers.all
      if (!all.length || coiled > 0.5) return
      bind(ember); gl.uniform3fv(ember.u("uCore"), colours.ember); gl.uniform3fv(ember.u("uRed"), burnt)
      gl.bindBuffer(gl.ARRAY_BUFFER, emberAt); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(all.flatMap((e) => [...at[e.block], e.own, e.life])), gl.DYNAMIC_DRAW)
      gl.bindVertexArray(emberVao); gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, all.length)
    }
    /** The web of the device guard in a ring: -1 where prompts go in, 1 where answers come out. */
    const drawShield = (side: number) => {
      if (!shield.show || coiled > 0.5) return
      bind(guard); struck.fill(-1); shield.hits.forEach((h, n) => { if (h.end === (side < 0 ? 0 : 1)) struck.set([h.z, h.y, h.age / SHIELD.life, h.slot], n * 4) })
      gl.uniform1f(guard.u("uEnd"), side * DARTS.gate); gl.uniform1f(guard.u("uSpin"), -side * turns[side < 0 ? 0 : 1]); gl.uniform1f(guard.u("uHole"), opening(shield.show))
      gl.uniform1f(guard.u("uShow"), shield.show); gl.uniform1f(guard.u("uTime"), still ? 0 : time); gl.uniform3fv(guard.u("uWarn"), colours.warn); gl.uniform4fv(guard.u("uHit"), struck)
      gl.bindVertexArray(shieldVao); gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4)
    }
    /** The sandboxes that stand farther away than the middle of the engine, or the others: the walls behind, what is in them, the walls before it. */
    const drawBenches = (behind: boolean) => {
      const depth = (p: V3 | readonly number[]) => p[0] * fwd[0] + (p[1] - stand[3]) * fwd[1] + p[2] * fwd[2], some = (p: readonly number[]) => depth(p) > 0 === behind, all = benches.large(some)
      if (!all.length || coiled > 0.5) return
      bind(glass); gl.uniform1f(glass.u("uLive"), live); gl.bindVertexArray(cubeVao); gl.bindBuffer(gl.ARRAY_BUFFER, cubeAt)
      for (const wall of [1, 0, 2]) {
        const now = wall ? all : benches.small(some, depth)
        gl.uniform1f(glass.u("uWall"), wall); gl.bufferData(gl.ARRAY_BUFFER, now, gl.DYNAMIC_DRAW); gl.drawElementsInstanced(gl.TRIANGLES, 36, gl.UNSIGNED_SHORT, 0, now.length / CUBE)
      }
    }
    const drawGusts = () => {
      const all = benches.wind()
      if (!all.length || coiled > 0.5) return
      bind(gust); gl.uniform1f(gust.u("uWidth"), light ? 1.7 : 2); gl.uniform1f(gust.u("uTime"), still ? 0 : time); gl.uniform1f(gust.u("uLive"), live)
      gl.bindBuffer(gl.ARRAY_BUFFER, gustAt); gl.bufferData(gl.ARRAY_BUFFER, all, gl.DYNAMIC_DRAW); gl.bindVertexArray(gustVao); gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, (BENDS + 1) * 2, all.length / GUST)
    }
    // the ring's end of the pipe is behind the blocks, or before them once the picture is turned
    const beyond = fwd[0] > 0

    gl.disable(gl.DEPTH_TEST); gl.enable(gl.BLEND)
    if (shown > 0.01) {
      hazy = 1
      gl.bindFramebuffer(gl.FRAMEBUFFER, sheets[0].to); gl.viewport(0, 0, sheets[0].w, sheets[0].h); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT)
      glow(); drawCoil(0); drawRays(); if (strength > 0.02) drawBlocks()
      hazy = 0
      gl.disable(gl.BLEND); gl.bindVertexArray(emptyVao); gl.useProgram(blur.p)
      for (const [a, b, x, y] of [[0, 1, 1, 0], [1, 0, 0, 1], [0, 2, 3, 0], [2, 3, 0, 1.6]]) {
        const s = sheets[a], t = sheets[b]
        gl.bindFramebuffer(gl.FRAMEBUFFER, t.to); gl.viewport(0, 0, t.w, t.h); gl.bindTexture(gl.TEXTURE_2D, s.tex)
        gl.uniform2f(blur.u("uStep"), x / s.w, y / s.h); gl.drawArrays(gl.TRIANGLES, 0, 3)
      }
      gl.enable(gl.BLEND)
    }

    gl.bindFramebuffer(gl.FRAMEBUFFER, null)   // also at rest: a resize leaves the last sheet bound
    gl.viewport(0, 0, canvas.width, canvas.height); gl.clearColor(...colours.bg, 1); gl.clear(gl.COLOR_BUFFER_BIT)
    cover(); drawBenches(true); if (coiled < 0.8) drawBlocks(true)
    glow(); drawShield(beyond ? 1 : -1); drawRays(); drawShell(false); if (beyond) drawDarts("motes")
    cover(); drawCoil(1); drawBlocks(); drawCoil(-1)
    glow(); drawShell(true); drawDarts("rays"); if (!beyond) drawDarts("motes")
    /** The beams of the lookups, and the lightning between experts. */
    const drawBolts = (only?: typeof bolts) => { for (const [lights, g, to, from, wide] of [[bolts, bolt, boltAt, boltVao, light ? 1.8 : 2.2], [zaps, zap, zapAt, zapVao, light ? 1.7 : 2]] as const) {
      if (only && lights !== only) continue
      let many = 0
      for (let k = 0; k < lights.length && coiled < 0.5; k += BOLT) if (lights[k + 3] > 0) sent.set(lights.subarray(k, k + BOLT), many++ * BOLT)
      if (!many) continue
      bind(g)
      gl.uniform1f(g.u("uWidth"), wide)
      if (g === zap) { cover(); gl.uniform3fv(g.u("uPage"), colours.bg) }
      gl.bindBuffer(gl.ARRAY_BUFFER, to); gl.bufferData(gl.ARRAY_BUFFER, sent.subarray(0, many * BOLT), gl.DYNAMIC_DRAW)
      gl.bindVertexArray(from); gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, (BENDS + 1) * 2, many); glow()
    } }
    drawBolts()
    if (shown > 0.01) {
      gl.useProgram(haze.p); gl.uniform1f(haze.u("uLight"), light ? 1 : 0); gl.uniform1i(haze.u("uFrom"), 0); gl.uniform1i(haze.u("uWide"), 1)
      gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, sheets[3].tex); gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, sheets[0].tex)
      gl.bindVertexArray(emptyVao); gl.drawArrays(gl.TRIANGLES, 0, 3)
    }
    bind(line)
    gl.uniform3fv(line.u("uColor"), colours["fg-3"]); gl.uniform1f(line.u("uAlpha"), (light ? 0.3 : 0.4)); gl.uniform1f(line.u("uSpin"), turn)
    gl.bindVertexArray(lineVao); gl.drawArrays(gl.LINES, 0, lineData.rings)
    const ring = (lineData.data.length / 4 - lineData.rings) / 2, base = colours["fg-3"].map((c, n) => c + (learnt[n] - c) * coiled)
    const drawRings = () => { bind(line); gl.bindVertexArray(lineVao); for (const [i, hue] of [colours.read, colours.ember].entries()) {
      gl.uniform3fv(line.u("uColor"), base.map((c, n) => { const own = c + (hue[n] - c) * Math.min(1, mouth[i] * 1.2) + (i ? (colours.fg[n] - c) * darts.show * 0.6 : 0); return own + (colours.warn[n] - own) * Math.min(1, shield.show * 2) }))
      gl.uniform1f(line.u("uAlpha"), (light ? 0.3 : 0.4) + Math.max(mouth[i], shield.show) * 0.55); gl.uniform1f(line.u("uSpin"), turns[i])
      gl.drawArrays(gl.LINES, lineData.rings + i * ring, ring)
    } }
    cover(); drawBenches(false); glow(); drawGusts()
    drawRings()
    let many = 0
    for (let k = 0; k < SLOTS * STRANDS; k++) {
      if (!(fly[k * 3 + 1] > 0)) continue
      going.set(seeds.subarray(k * 4, k * 4 + 4), many * 7); going.set(fly.subarray(k * 3, k * 3 + 3), many++ * 7 + 4)
    }
    const drawWind = () => {
    if (!many) return
    bind(wind)
    gl.uniform1f(wind.u("uWidth"), light ? 1.8 : 2.2); gl.uniform1f(wind.u("uTime"), time); gl.uniform3fv(wind.u("uAir"), air); gl.uniform3fv(wind.u("uThread"), threads)
    gl.uniform3fv(wind.u("uGust"), ["s0", "s1", "s2", "s3", "gpu0", "gpu1"].flatMap((n) => colours[n]))
    gl.bindBuffer(gl.ARRAY_BUFFER, flyAt); gl.bufferData(gl.ARRAY_BUFFER, going.subarray(0, many * 7), gl.DYNAMIC_DRAW)
    gl.bindVertexArray(windVao); gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, (BENDS + 1) * 2, many)
    }
    drawWind()
    drawShield(beyond ? -1 : 1)
    drawEmbers()

    // one part stands out: the page's colour comes over all, and that part is drawn once more on it
    if (to.spot) spot = to.spot
    veiled += ((to.spot ? 0.86 : 0) - veiled) * toward(7)
    if (!spot || veiled < 0.01) { spot = null; return }
    cover(); gl.useProgram(veil.p); gl.uniform4f(veil.u("uVeil"), ...colours.bg, veiled); gl.bindVertexArray(emptyVao); gl.drawArrays(gl.TRIANGLES, 0, 3)
    if (spot === "blocks" || spot === "picks" || spot === "heat") drawBlocks()
    if (spot === "table" || (spot === "training" && pack)) drawBlocks(true)
    glow()
    if (spot === "heat") drawEmbers()
    if (spot === "benches") { cover(); drawBenches(true); drawBenches(false); glow(); drawGusts() }
    if (spot === "shield") { drawRings(); drawWind(); drawShield(-1); drawShield(1) }
    if (spot === "copies") { drawShell(false); drawShell(true) }
    if (spot === "vectors") { drawDarts("rays"); drawDarts("motes") }
    if (spot === "training") { drawRays(); drawCoil(0) }
    if (spot === "table") drawBolts(bolts)
    if (spot === "picks") drawBolts(zaps)
    if (spot === "rings") drawRings()
    if (spot === "wind" || spot === "picks") drawWind()
  }

  // turn it by dragging the free area; it swings back when let go. Not where a page took the picture away: a press there belongs to the page's text and fields
  let from: { x: number; y: number } | null = null
  const down = (e: PointerEvent) => { if (e.pointerType === "touch" || !(e.target as Element).closest?.("[data-stage]:not([data-stage=off])")) return; e.preventDefault(); from = { x: e.clientX, y: e.clientY } }
  const move = (e: PointerEvent) => { if (from) { toYaw = (from.x - e.clientX) / 220; toPitch = Math.max(-0.3, Math.min(0.9, (e.clientY - from.y) / 260)) } }
  const release = () => { from = null; toYaw = toPitch = 0 }
  const gone = new AbortController()
  if (!still) for (const [name, fn] of [["pointerdown", down], ["pointermove", move], ["pointerup", release], ["pointercancel", release]] as const) window.addEventListener(name, fn, { signal: gone.signal })

  theme()
  const sending: { fence: WebGLSync; at: number }[] = []
  // at most 60 frames a second, also on a faster screen
  const loop = (now: number) => {
    // a slow card must not get a queue of frames which the page would have to wait for. A card tells late that it is done, so some may be under way
    while (sending.length && (gl.getSyncParameter(sending[0].fence, gl.SYNC_STATUS) !== gl.UNSIGNALED || now - sending[0].at > 1000)) gl.deleteSync(sending.shift()!.fence)
    const due = () => (off ? EVERY.off : every), now60 = due() === EVERY.full
    if (sending.length < (every >= EVERY.dim ? 1 : 3) && now >= held && now - last > due() * (now60 ? 1 : 0.7)) {
      timing?.begin(); draw(now); timing?.end()
      const fence = off ? null : gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0)
      if (fence) sending.push({ fence, at: now })
    }
    // between two frames of a slower picture the browser has nothing to do at all; those keep the beat of the page's other drawings
    const wait = Math.max(held - now, due() > EVERY.full ? toBeat(performance.now(), due()) : last + due() - now - 8)
    if (wait > 12 || due() > EVERY.full) timer = setTimeout(() => { raf = requestAnimationFrame(loop) }, wait)
    else raf = requestAnimationFrame(loop)
  }
  if (!still) raf = requestAnimationFrame(loop)

  const setNames = (list: Training["names"]) => {
    const key = list.map((n) => n.key).join("\n")
    if (key === nameKey) return
    nameKey = key
    // those learnt before this page was opened are lit without a flash
    seat = seats(list.map((n) => n.key), PLATES); nameOf.fill(-1); seat.forEach((id, i) => { nameOf[id] = i })
    names = new Float32Array(list.flatMap((n) => [0, 0, 0, n.learnt ? 0.03 : 0, random()]))
  }

  return {
    theme,
    update(d) {
      const t = d.training, before = data.training
      data = d; if (colours.s0) paint()
      if (d.tier.length !== count) {
        count = d.tier.length; const b = blocks(count); side = b.side; at = b.at
        state = new Float32Array(count * 4).fill(-1); glowing = new Float32Array(count * 4)
        gl.bindBuffer(gl.ARRAY_BUFFER, blockAt); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([...b.at].reverse().flat()), gl.STATIC_DRAW)
        // every layer has the turns 0..1 spread evenly over its blocks, so that a slot keeps its share in each
        own = spread(count, side * side); gl.bindBuffer(gl.ARRAY_BUFFER, blockOwn); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([...own].reverse()), gl.STATIC_DRAW)
      }
      if (t) {
        kept = t; setNames(t.names)
        if (!still && before && before.kind === t.kind && ((before.step && t.step > before.step) || (t.mode === "done" && before.mode !== "done"))) {
          flash = 1
          if (t.kind === "pack") rings.push({ r: BOWL.hole - 0.1, speed: 0.75, strong: 1, hue: [...colours.ok] })
        }
      }
      if (still) draw(performance.now())
    },
    yield() {
      if (still) return
      held = performance.now() + YIELD
      if (off) last = 0
      cancelAnimationFrame(raf); clearTimeout(timer); timer = setTimeout(() => { raf = requestAnimationFrame(loop) }, YIELD)
    },
    destroy() { cancelAnimationFrame(raf); clearTimeout(timer); gone.abort(); gl.getExtension("WEBGL_lose_context")?.loseContext() },
  }
}
