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
 *
 * Training has a picture of its own, and the experts, which are not trained, are dark glass in it:
 * - a LoRA: its two small matrices wind around the pipe as a double coil of glass, lit as far as the steps are made. A light runs
 *   forward through the layers and a stronger one back, as in a training step; each layer flashes as it passes. A new step flashes.
 * - a knowledge pack: the n-gram table lies under the pipe, and every name it teaches is a cell of it. A light goes from the open
 *   names up through the layers and comes back stronger into their cells. A learnt name bursts and stays lit; one that opens
 *   again goes out. A finished round runs through the table as a ring.
 * - a pack beside the engine: the blocks of the lent card leave the pipe for a deck between it and the table, in the training's
 *   colour. The wind stays with the pipe, the training's light with the deck.
 */
import { BEAM_FS, BEAM_VS, BLUR_FS, COIL_FS, COIL_VS, FULL_VS, HAZE_FS, BOLT_FS, BOLT_VS, LINE_FS, LINE_VS, SLOTS, SPOT_FS, SPOT_VS, TABLE_FS, TABLE_VS, THREAD_FS, THREAD_VS, WIND_FS, WIND_VS, blockFs, blockVs } from "./glsl"
import { BOWL, blocks, cells, deck, LAYERS, LENGTH, heldPlates, lookups, pass, plates, SIDE, waves, type Training, type V3 } from "./training"

export interface Stream { mode: "off" | "read" | "write" | "hold"; /** 0..1, how dense and how fast */ rate: number }
export interface SceneData {
  tier: readonly number[]; heat: readonly number[]; streams: readonly Stream[]; live: boolean; training: Training | null
  /** The engine sleeps, also for a training: its blocks are dark glass. */
  asleep: boolean
  /** 0..1, how much of the model is in place. */
  filled: number
  /** It is waking; nobody knows how far. */
  waking: boolean
  /** The blocks of the card that is lent to the training, while it is. */
  lent: readonly boolean[] | null
  /** The rows of the n-gram table held in RAM, 0..1 of their room, and the share of the lookups that go to the SSD. Null: the engine does not say. */
  table: { filled: number; ssd: number } | null
}
/** The free area of the canvas to centre the picture in, in pixels. `calm`: behind a page that is read, at half the frames. `snap`: follow at once. */
export interface Layout { x: number; y: number; w: number; h: number; calm: boolean; snap: boolean }
export interface Scene { update(d: SceneData): void; theme(): void; destroy(): void }

const STRANDS = 110, BENDS = 24, THICK = 0.36
const PIXELS = 2560 * 1440   // at most so many are drawn; a larger window gets them enlarged
const BOLTS = 64, BOLT = 10, PLATES = plates().length
const COIL = 240, FLOOR = -SIDE / 2 - 1.9   // pieces of a coil; the height of the floor
/** How the camera stands: turned, tilted, how near, and the height it looks at. */
const VIEWS = { engine: [-0.62, 0.36, 0.86, -1.25], lora: [-0.5, 0.3, 1.08, 0], pack: [-0.52, 0.4, 0.98, -1.15], beside: [-0.52, 0.34, 0.8, -1.35] } as const

/** Two triangles a face: corner, normal. */
function cube(): Float32Array {
  const v: number[] = []
  for (let axis = 0; axis < 3; axis++) for (const s of [-1, 1]) for (const [a, b] of [[-1, -1], [1, -1], [1, 1], [-1, -1], [1, 1], [-1, 1]]) {
    const p = [0, 0, 0], n = [0, 0, 0]
    p[axis] = n[axis] = s; p[(axis + 1) % 3] = a; p[(axis + 2) % 3] = b
    v.push(...p, ...n)
  }
  return new Float32Array(v)
}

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
  const working = program(blockVs(false), blockFs(false)), moody = program(blockVs(true), blockFs(true)), wind = program(WIND_VS, WIND_FS), line = program(LINE_VS, LINE_FS), coil = program(COIL_VS, COIL_FS), table = program(TABLE_VS, TABLE_FS), bolt = program(BOLT_VS, BOLT_FS)
  const spot = program(SPOT_VS, SPOT_FS), beam = program(BEAM_VS, BEAM_FS), thread = program(THREAD_VS, THREAD_FS), blur = program(FULL_VS, BLUR_FS), haze = program(FULL_VS, HAZE_FS)
  const buffer = (data?: Float32Array) => { const b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b); if (data) gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW); return b }
  const attr = (b: WebGLBuffer | null, loc: number, size: number, each: number, stride = 0, offset = 0) => { gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, size, gl.FLOAT, false, stride, offset); gl.vertexAttribDivisor(loc, each) }
  const vao = (fill: () => void) => { const v = gl.createVertexArray(); gl.bindVertexArray(v); fill(); return v }
  const strip = (pieces: number) => buffer(new Float32Array(Array.from({ length: pieces + 1 }, (_, i) => [-1, i / pieces, 1, i / pieces]).flat()))

  // glass has to be drawn from far to near; seen from the left and above that is the last expert first
  const box = buffer(cube()), blockAt = buffer(), blockState = buffer(), blockBy = buffer()
  const blockVao = vao(() => { attr(box, 0, 3, 0, 24); attr(box, 1, 3, 0, 24, 12); attr(blockAt, 2, 3, 1); attr(blockState, 3, 4, 1); attr(blockBy, 4, 4, 1) })

  let rnd = 7
  const random = () => (rnd = (rnd * 16807) % 2147483647) / 2147483647
  const seeds = new Float32Array(SLOTS * STRANDS * 4), fly = new Float32Array(SLOTS * STRANDS * 3), pace = new Float32Array(SLOTS * STRANDS)
  for (let i = 0; i < SLOTS * STRANDS; i++) {
    // a lane between two rows of blocks, or between two columns
    const gap = (Math.floor(random() * 7) / 6 - 0.5 + (random() - 0.5) * 0.03) * SIDE, free = (random() - 0.5) * SIDE
    seeds.set([Math.floor(i / STRANDS), ...(i % 2 ? [gap, free] : [free, gap]), random()], i * 4)
  }
  const flyAt = buffer(), ribbon = strip(BENDS), quad = buffer(new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1])), nameAt = buffer()
  const windVao = vao(() => { attr(ribbon, 0, 2, 0); attr(buffer(seeds), 1, 4, 1); attr(flyAt, 2, 3, 1) })
  const lineData = lines(), lineVao = vao(() => attr(buffer(lineData.data), 0, 4, 0))
  const coilVao = vao(() => attr(strip(COIL), 0, 2, 0)), quadVao = vao(() => attr(quad, 0, 2, 0)), emptyVao = vao(() => {})
  const [spotVao, threadVao] = [quad, ribbon].map((shape) => vao(() => { attr(shape, 0, 2, 0); attr(nameAt, 1, 4, 1, 20); attr(nameAt, 2, 1, 1, 20, 16) }))

  // the n-gram table: plates of the same glass as the blocks, and the beams of its lookups: from (3), age, to (3), colour (3)
  // hue and glow by the plate's id, the rest in the order they are drawn: at (3), up (4); colour and strength (4)
  const plateState = new Float32Array(PLATES * 4), platePlace = new Float32Array(PLATES * 7), plateHue = new Float32Array(PLATES * 3), hot = new Float32Array(PLATES), plateLook = buffer(), plateAt = buffer()
  const plateVao = vao(() => { attr(box, 0, 3, 0, 24); attr(box, 1, 3, 0, 24, 12); attr(plateAt, 2, 3, 1, 28); attr(plateLook, 3, 4, 1); attr(plateAt, 4, 4, 1, 28, 12) })
  const bolts = new Float32Array(BOLTS * BOLT), boltFrom = new Int16Array(BOLTS), boltAt = buffer(), asks = new Float32Array(SLOTS), rings: { r: number; speed: number; strong: number; hue: number[] }[] = [], QUIET = new Float32Array(SLOTS * 2)
  const boltVao = vao(() => { attr(ribbon, 0, 2, 0); attr(boltAt, 1, 4, 1, 40); attr(boltAt, 2, 3, 1, 40, 16); attr(boltAt, 3, 3, 1, 40, 28) })
  let nextBolt = 0, sinceWave = 0, waveSlot = 0

  // the haze: what shines is drawn small, blurred twice and laid over the picture. Two sheets of a quarter, two of an eighth
  const sheets = Array.from({ length: 4 }, () => ({ tex: gl.createTexture(), to: gl.createFramebuffer(), w: 0, h: 0 }))
  const resize = (w: number, h: number) => sheets.forEach((s, i) => {
    s.w = Math.max(1, w >> (i < 2 ? 2 : 3)); s.h = Math.max(1, h >> (i < 2 ? 2 : 3))
    gl.bindTexture(gl.TEXTURE_2D, s.tex); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, s.w, s.h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null)
    for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v)
    gl.bindFramebuffer(gl.FRAMEBUFFER, s.to); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, s.tex, 0)
  })

  let data: SceneData = { tier: [], heat: [], streams: [], live: false, training: null, asleep: false, filled: 1, waking: false, lent: null, table: null }, count = 0, state = new Float32Array(0), side = 1, at: V3[] = []
  let colours: Record<string, V3> = {}, light = false, hues: number[] = []
  const pulse = new Float32Array(SLOTS * 2), due = new Float32Array(SLOTS), pick = new Uint16Array(SLOTS), flow = new Float32Array(SLOTS).fill(1)
  const mouth = [0, 0], turns = [0, 0]   // the rings where prompts go in and answers come out: how lit, how far turned
  let full = -1, sweep: V3 = [0, 0, 26], ready = -1   // how much is in place, the light that goes along, since when it is up
  let place: Layout | null = null, calmSince = 0, spin = 0.12, stand: number[] = [...VIEWS.engine]
  let live = still ? 1 : 0, turn = 0, raf = 0, last = 0, time = 40
  // training: how visible it is, the coil, the table; how far wound up or laid out; how far done; the time in its pass; its last flash
  let shown = 0, dim = 0, coiled = 0, tabled = 0, wound = 0, done = 0, clock = 0, strength = 0, flash = 0, hold = 0, learn: V3 | null = null, kept: Training | null = null
  let lent = 0, below = { top: -SIDE / 2, bottom: -SIDE / 2 }, lentKey = "", floor = FLOOR
  let names = new Float32Array(0), nameKey = ""   // five numbers a name: x, z, how learnt, its burst, its own
  let yaw = 0, pitch = 0, toYaw = 0, toPitch = 0

  const theme = () => {
    const c = document.createElement("canvas").getContext("2d", { willReadFrequently: true })!, css = getComputedStyle(canvas)
    c.canvas.width = c.canvas.height = 1
    colours = Object.fromEntries(["s0", "s1", "s2", "s3", "gpu0", "gpu1", "ram", "err", "ok", "read", "ember", "fg", "fg-3", "bg"].map((n) => {
      c.fillStyle = css.getPropertyValue(`--${n}`); c.fillRect(0, 0, 1, 1)
      const [r, g, b] = c.getImageData(0, 0, 1, 1).data
      return [n, [r / 255, g / 255, b / 255] as V3]
    }))
    hues = Array.from({ length: SLOTS }, (_, i) => colours[`s${i % 4}`]).flat()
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
      const k = i * 5 + 2, to = t.names[i]?.learnt ? 1 : 0
      names[k + 1] = Math.max(0, names[k + 1] - dt / 1.5)
      if (to && names[k] < 0.02 && wound > 1.05 && !still) names[k + 1] = 1   // it was open until now
      if (wound > 0.6) names[k] = still ? to : names[k] + (to - names[k]) * toward(to ? 5 : 1.5)
    }
    const p = pass(t?.kind ?? "lora", !now || still || wound < 1.05 ? "rest" : now.mode, clock)
    strength += (p.strength - strength) * toward(p.strength ? 9 : 5)
    lent += ((data.lent ? 1 : 0) - lent) * (still ? 1 : 0) + (still ? 0 : Math.sign((data.lent ? 1 : 0) - lent) * Math.min(Math.abs((data.lent ? 1 : 0) - lent), dt / 2.6))
    floor += ((lent > 0.02 ? below.bottom - 1.9 : FLOOR - 0.95 * tabled) - floor) * slow
    return p
  }

  /** The lookups of the slots at work: how old their beams are, which plates still glow. */
  function look(dt: number) {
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
      plateState[k * 4 + 3] = Math.max((!data.table ? 0.06 + 0.3 * arm : id < held ? 0.14 + 0.34 * arm : 0.03 + 0.1 * arm) + lift * 0.8, hot[id])
    })
    boltFrom.forEach((id, i) => bolts.set(where[id], i * BOLT))
  }

  function draw(now: number) {
    if (!built()) { if (still && stage === "building") { cancelAnimationFrame(raf); raf = requestAnimationFrame(draw) } return }
    const dt = Math.min(0.05, (now - last) / 1000 || 0), to = layout(), w = canvas.clientWidth, h = canvas.clientHeight, dpr = Math.min(1.5, devicePixelRatio || 1, Math.sqrt(PIXELS / (w * h || 1)))
    last = now
    if (!w || !h || !gl) return
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) { canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr); resize(canvas.width, canvas.height) }
    const toward = (speed: number) => (still ? 1 : 1 - Math.exp(-dt * speed)), slow = toward(1.3), quick = toward(6)
    const from: Layout = !place || to.snap || still ? to : place
    place = { ...to, x: from.x + (to.x - from.x) * quick, y: from.y + (to.y - from.y) * quick, w: from.w + (to.w - from.w) * quick, h: from.h + (to.h - from.h) * quick }
    if (!to.calm) calmSince = 0
    else calmSince ||= now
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
      turns[i] += dt * (spin + 0.9 * mouth[i])
    }

    // the camera sways around the slabs; their size follows the free area
    const view = VIEWS[!data.training ? "engine" : data.training.kind === "lora" ? "lora" : data.lent ? "beside" : "pack"]
    stand = stand.map((v, i) => v + (view[i] - v) * slow)
    const y = stand[0] + yaw + (still ? 0 : Math.sin(now / 9000) * 0.1), tilt = stand[1] + pitch + (still ? 0 : Math.sin(now / 13000) * 0.03), D = 20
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
      const many = on ? STRANDS * (read ? 0.6 + 0.4 * s.rate : 0.35 + 0.4 * s.rate) : s && !hold && data.live && full > 0.99 ? 1.5 : 0, speed = read ? 0.27 : on ? 0.2 : 0.13
      due[i] = Math.min(6, due[i] + dt * many * speed)
      for (let n = 0; n < STRANDS; n++) {
        const k = i * STRANDS + n, f = k * 3
        if (still) { fly.set([seeds[k * 4 + 3] * 1.1, n < many ? 0.12 : 0, 1], f); continue }
        if (!fly[f + 1]) continue
        fly[f] += dt * pace[k] * flow[i]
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
    look(dt)
    gl.bindBuffer(gl.ARRAY_BUFFER, blockState); gl.bufferData(gl.ARRAY_BUFFER, state, gl.DYNAMIC_DRAW)
    gl.bindBuffer(gl.ARRAY_BUFFER, nameAt); gl.bufferData(gl.ARRAY_BUFFER, names, gl.DYNAMIC_DRAW)

    const cx = place.x + place.w / 2, cy = place.y + place.h / 2, half = (SIDE / side / 2) * 0.64
    const pack = tabled > coiled, under = lent > 0.02 ? below.bottom : -SIDE / 2, band = lent > 0.02 ? [below.bottom, below.top, 1] : [-SIDE / 2, SIDE / 2, pack ? 1 : 0]
    /** The deck is under way or there: its blocks lie behind the pipe's, so they are drawn first. */
    const apart = lent > 0
    let glowing = 0   // 1: drawing for the haze
    const bind = (g: Program) => {
      gl.useProgram(g.p)
      gl.uniform3fv(g.u("uEye"), eye); gl.uniform3fv(g.u("uRight"), right); gl.uniform3fv(g.u("uUp"), up); gl.uniform3fv(g.u("uFwd"), fwd)
      gl.uniform2f(g.u("uCentre"), cx, cy); gl.uniform2f(g.u("uSize"), w, h); gl.uniform1f(g.u("uFocal"), focal)
      gl.uniform1f(g.u("uLight"), light ? 1 : 0); gl.uniform2fv(g.u("uSlot"), pulse); gl.uniform3fv(g.u("uHue"), hues)
      gl.uniform3f(g.u("uPass"), p.at, strength * (p.lift < 1 && pack ? 0 : 1), p.way); gl.uniform3fv(g.u("uLearn"), learnt); gl.uniform3fv(g.u("uBand"), band)
      gl.uniform1f(g.u("uFloor"), floor); gl.uniform1f(g.u("uTable"), Math.min(1, wound)); gl.uniform1f(g.u("uShow"), tabled * (1 - 0.35 * hold)); gl.uniform1f(g.u("uGlow"), glowing)
      gl.uniform3f(g.u("uBeat"), p.lift, strength, p.way)
    }
    // light on dark adds up; on a light page it covers
    const glow = () => gl.blendFunc(gl.ONE, light ? gl.ONE_MINUS_SRC_ALPHA : gl.ONE), cover = () => gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA)
    const drawBlocks = (table = false) => {
      if (!count && !table) return
      const moods = dim > 0.001 || full < 0.996 || sweep[1] > 0.004, block = moods ? moody : working
      bind(block)
      gl.uniform3f(block.u("uHalf"), THICK / 2, half, half); gl.uniform1f(block.u("uLive"), live); gl.uniform1f(block.u("uLent"), table ? 0 : lent)
      if (moods) {
        gl.uniform1f(block.u("uDim"), dim); gl.uniform1f(block.u("uBreath"), still ? 1 : 0.86 + 0.14 * Math.sin(time * 0.9)); gl.uniform1f(block.u("uFull"), full); gl.uniform3fv(block.u("uFront"), ready > 0 ? colours.ok : colours.read); gl.uniform3fv(block.u("uSweep"), sweep)
      }
      if (table) {
        // the waves of the slots are the pipe's; for a training, which has a table of its own, the plates shrink away
        const size = 1 - Math.min(1, shown * 1.2)
        gl.uniform3f(block.u("uHalf"), 0.16 * size, 0.04 * size, 0.142 * size); gl.uniform2fv(block.u("uSlot"), QUIET); gl.uniform1i(block.u("uPart"), 0); gl.uniform1f(block.u("uBowl"), 1)
        gl.bindBuffer(gl.ARRAY_BUFFER, plateLook); gl.bufferData(gl.ARRAY_BUFFER, plateState, gl.DYNAMIC_DRAW)
        gl.bindBuffer(gl.ARRAY_BUFFER, plateAt); gl.bufferData(gl.ARRAY_BUFFER, platePlace, gl.DYNAMIC_DRAW)
        gl.bindVertexArray(plateVao); gl.drawArraysInstanced(gl.TRIANGLES, 0, 36, PLATES)
        return
      }
      gl.uniform1f(block.u("uBowl"), 0)
      gl.bindVertexArray(blockVao)
      for (const part of apart ? [1, 2] : [0]) { gl.uniform1i(block.u("uPart"), part); gl.drawArraysInstanced(gl.TRIANGLES, 0, 36, count) }
    }
    /** The half of the coil behind the blocks (1), in front of them (-1), or all of it (0). */
    const drawCoil = (face: number) => {
      if (coiled < 0.01) return
      bind(coil)
      gl.uniform1f(coil.u("uWound"), wound); gl.uniform1f(coil.u("uDone"), done); gl.uniform1f(coil.u("uShow"), coiled * (1 - 0.35 * hold)); gl.uniform1f(coil.u("uSpin"), turn); gl.uniform1f(coil.u("uFace"), face)
      gl.uniform1f(coil.u("uFlash"), flash); gl.uniform1f(coil.u("uTube"), 0.062)
      gl.bindVertexArray(coilVao); gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, (COIL + 1) * 2, 2 + LAYERS)
    }
    const drawTable = () => {
      if (tabled < 0.01) return
      const many = names.length / 5
      if (!glowing) {
        bind(table)
        gl.uniform3fv(table.u("uColor"), colours["fg-3"]); gl.uniform1f(table.u("uRound"), data.training?.kind === "pack" || kept?.kind === "pack" ? flash : 0)
        gl.bindVertexArray(quadVao); gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4)
      }
      gl.bindVertexArray(spotVao)
      for (const g of [spot, beam]) { bind(g); gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, many) }
      bind(thread)
      gl.uniform1f(thread.u("uUnder"), under); gl.uniform1f(thread.u("uWidth"), light ? 1.7 : 2); gl.uniform1f(thread.u("uHold"), hold)
      gl.bindVertexArray(threadVao); gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, (BENDS + 1) * 2, many)
    }

    gl.disable(gl.DEPTH_TEST); gl.enable(gl.BLEND)
    if (shown > 0.01) {
      glowing = 1
      gl.bindFramebuffer(gl.FRAMEBUFFER, sheets[0].to); gl.viewport(0, 0, sheets[0].w, sheets[0].h); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT)
      glow(); drawCoil(0); drawTable(); if (strength > 0.02) drawBlocks()
      glowing = 0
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
    glow(); drawTable()
    cover(); if (shown < 0.8) drawBlocks(true)
    drawCoil(1); drawBlocks(); drawCoil(-1)
    glow()
    if (bolts.some((v, i) => i % BOLT === 3 && v > 0) && shown < 0.5) {
      bind(bolt)
      gl.uniform1f(bolt.u("uWidth"), light ? 1.8 : 2.2)
      gl.bindBuffer(gl.ARRAY_BUFFER, boltAt); gl.bufferData(gl.ARRAY_BUFFER, bolts, gl.DYNAMIC_DRAW)
      gl.bindVertexArray(boltVao); gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, (BENDS + 1) * 2, BOLTS)
    }
    if (shown > 0.01) {
      gl.useProgram(haze.p); gl.uniform1f(haze.u("uLight"), light ? 1 : 0); gl.uniform1i(haze.u("uFrom"), 0); gl.uniform1i(haze.u("uWide"), 1)
      gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, sheets[3].tex); gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, sheets[0].tex)
      gl.bindVertexArray(emptyVao); gl.drawArrays(gl.TRIANGLES, 0, 3)
    }
    bind(line)
    gl.uniform3fv(line.u("uColor"), colours["fg-3"]); gl.uniform1f(line.u("uAlpha"), (light ? 0.3 : 0.4) * (1 - tabled)); gl.uniform1f(line.u("uSpin"), turn); gl.uniform1f(line.u("uDrop"), FLOOR - floor)
    gl.bindVertexArray(lineVao); if (tabled < 0.99) gl.drawArrays(gl.LINES, 0, lineData.rings)
    gl.uniform1f(line.u("uAlpha"), (light ? 0.3 : 0.4) * (1 - tabled * (1 - lent))); gl.uniform1f(line.u("uDrop"), 0)
    const ring = (lineData.data.length / 4 - lineData.rings) / 2, base = colours["fg-3"].map((c, n) => c + (learnt[n] - c) * coiled)
    for (const [i, hue] of [colours.read, colours.ember].entries()) {
      gl.uniform3fv(line.u("uColor"), base.map((c, n) => c + (hue[n] - c) * Math.min(1, mouth[i] * 1.2)))
      gl.uniform1f(line.u("uAlpha"), (light ? 0.3 : 0.4) * (1 - tabled * (1 - lent)) + mouth[i] * 0.55); gl.uniform1f(line.u("uSpin"), turns[i])
      gl.drawArrays(gl.LINES, lineData.rings + i * ring, ring)
    }
    if (!fly.some((v, i) => i % 3 === 1 && v > 0)) return   // no strand is under way
    bind(wind)
    gl.uniform1f(wind.u("uWidth"), light ? 1.8 : 2.2); gl.uniform1f(wind.u("uTime"), time)
    gl.uniform3fv(wind.u("uGust"), ["s0", "s1", "s2", "s3", "gpu0", "gpu1"].flatMap((n) => colours[n]))
    gl.bindBuffer(gl.ARRAY_BUFFER, flyAt); gl.bufferData(gl.ARRAY_BUFFER, fly, gl.DYNAMIC_DRAW)
    gl.bindVertexArray(windVao); gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, (BENDS + 1) * 2, SLOTS * STRANDS)
  }

  // turn it by dragging the free area; it swings back when let go
  let from: { x: number; y: number } | null = null
  const down = (e: PointerEvent) => { if (e.pointerType === "touch" || !(e.target as Element).closest?.("[data-stage]")) return; e.preventDefault(); from = { x: e.clientX, y: e.clientY } }
  const move = (e: PointerEvent) => { if (from) { toYaw = (from.x - e.clientX) / 220; toPitch = Math.max(-0.3, Math.min(0.9, (e.clientY - from.y) / 260)) } }
  const release = () => { from = null; toYaw = toPitch = 0 }
  const off = new AbortController()
  if (!still) for (const [name, fn] of [["pointerdown", down], ["pointermove", move], ["pointerup", release], ["pointercancel", release]] as const) window.addEventListener(name, fn, { signal: off.signal })

  theme()
  // at most 60 frames a second, also on a faster screen
  const loop = (now: number) => { raf = requestAnimationFrame(loop); if (now - last > (calmSince && now - calmSince > 800 ? 30 : 15)) draw(now) }
  if (!still) raf = requestAnimationFrame(loop)

  /** Which blocks go to the deck. The last ones are kept while they come back. */
  const setLent = () => {
    const key = data.lent ? data.lent.map(Number).join("") : lentKey
    if (key === lentKey && key.length === count) return
    lentKey = key
    const is = at.map((_, i) => key[i] === "1"), d = deck(at, is, side)
    below = { top: d.top, bottom: d.bottom }
    gl.bindBuffer(gl.ARRAY_BUFFER, blockBy); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(d.by.map((v, i) => [...v, is[i] ? 1 : 0]).reverse().flat()), gl.STATIC_DRAW)
  }
  const setNames = (list: Training["names"]) => {
    const key = list.map((n) => n.key).join("\n")
    if (key === nameKey) return
    nameKey = key
    // those learnt before this page was opened are lit without a burst
    names = new Float32Array(cells(list.map((n) => n.key)).flatMap(([x, z], i) => [x, z, list[i].learnt ? 0.03 : 0, 0, random()]))
  }

  return {
    theme,
    update(d) {
      const t = d.training, before = data.training
      data = d
      if (d.tier.length !== count) {
        count = d.tier.length; const b = blocks(count); side = b.side; at = b.at; lentKey = "-"
        state = new Float32Array(count * 4).fill(-1)
        gl.bindBuffer(gl.ARRAY_BUFFER, blockAt); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([...b.at].reverse().flat()), gl.STATIC_DRAW)
      }
      setLent()
      if (t) {
        kept = t; setNames(t.names)
        if (!still && before && before.kind === t.kind && ((before.step && t.step > before.step) || (t.mode === "done" && before.mode !== "done"))) flash = 1
      }
      if (still) draw(performance.now())
    },
    destroy() { cancelAnimationFrame(raf); off.abort(); gl.getExtension("WEBGL_lose_context")?.loseContext() },
  }
}
