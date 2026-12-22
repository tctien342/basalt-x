/**
 * The engine drawn in 3D from its live readings (WebGL 2, no library). The sampled experts stand as plates along the x axis,
 * first layer at the left, in the colour of the place they live, brighter the more they were used lately. A slot that reads
 * sends blue streaks into the plates; a slot that generates sends orange ones through and back round to itself.
 * Everything is placed in screen pixels around the `stage` box, so streams start exactly at the slot rows beside it.
 */
export interface Stream { mode: "off" | "read" | "write"; /** 0..1, how many streaks and how fast */ rate: number }
export interface SceneData { tier: readonly number[]; heat: readonly number[]; streams: readonly Stream[]; live: boolean }
export interface Box { x: number; y: number; w: number; h: number }
/** Where to draw, in pixels of the canvas: the free area, and the start point of each slot. */
export interface Layout { stage: Box; slots: { x: number; y: number }[] }
export interface Scene { update(d: SceneData): void; theme(): void; destroy(): void }

export const SLOTS = 8
const STREAKS = 170, PLATES = 16, LENGTH = 10, SIDE = 4.4
type V3 = [number, number, number]

const COMMON = `#version 300 es
precision highp float;
uniform vec3 uEye, uRight, uUp, uFwd; uniform vec2 uCentre, uSize; uniform float uFocal;
vec3 view(vec3 p) { p -= uEye; return vec3(dot(p, uRight), dot(p, uUp), dot(p, uFwd)); }
vec2 screen(vec3 v) { return uCentre + uFocal * vec2(v.x, -v.y) / max(v.z, .5); }
vec4 clip(vec2 px) { return vec4(px.x / uSize.x * 2. - 1., 1. - px.y / uSize.y * 2., 0., 1.); }
`
const STREAMS = `const int N = ${SLOTS}; uniform vec4 uSlot[N]; uniform vec3 uPhase[N];`   // slot: start point, mode; phase: phase, density, strength

const CELL_VS = `${COMMON}${STREAMS}
layout(location=0) in vec2 q; layout(location=1) in vec3 at; layout(location=2) in vec2 tierHeat;
uniform float uCell; uniform vec3 uTier[4], uRead, uWrite; uniform float uLive;
out vec2 vq; out vec4 vc;
void main() {
  vec3 v = view(at + vec3(0., q.yx * uCell * .5 * 1.7));
  gl_Position = clip(screen(v)); vq = q * 1.7;
  float x = at.x / ${LENGTH.toFixed(1)} + .5, wave = 0.; vec3 tint = vec3(0.);
  for (int i = 0; i < N; i++) {
    if (uSlot[i].w < .5) continue;
    float d = x - fract(uPhase[i].x * (uSlot[i].w < 1.5 ? 1.6 : 3.) + float(i) * .27) * 1.5 + .25;
    float g = exp(-d * d * 260.) * uPhase[i].z * .75; wave += g; tint += g * (uSlot[i].w < 1.5 ? uRead : uWrite);
  }
  vec3 c = mix(uTier[int(tierHeat.x)], tint / max(wave, 1e-3), min(wave, .8));
  c = mix(vec3(dot(c, vec3(.33))), c, .25 + .75 * uLive);
  float b = (.12 + 1.1 * pow(tierHeat.y, 1.4)) * (.35 + .65 * uLive) + wave * .8;
  vc = vec4(c, b * clamp(1.75 - v.z / uFocalZ, .45, 1.2));
}`.replace("uniform float uLive;", "uniform float uLive, uFocalZ;")
const CELL_FS = `#version 300 es
precision highp float; in vec2 vq; in vec4 vc; out vec4 o; uniform float uLight;
void main() {
  vec2 d = abs(vq) - .74; float s = length(max(d, 0.)) + min(max(d.x, d.y), 0.) - .1, aa = fwidth(s);
  float inside = 1. - smoothstep(-aa, aa, s), edge = 1. - smoothstep(.02, .06 + aa, abs(s + .04)), glow = exp(-max(s, 0.) * 5.) * (1. - inside);
  float fade = 1. - smoothstep(1.25, 1.7, max(abs(vq.x), abs(vq.y)));
  float a = (inside * .5 + edge * .62 + glow * fade * .5 * vc.a * (1. - uLight)) * vc.a;
  o = vec4(vc.rgb * a, a * mix(.35, 1., uLight));
}`

const STREAK_VS = `${COMMON}${STREAMS}
layout(location=0) in vec2 q; layout(location=1) in vec4 seed;   // slot, offset, two for the spread
uniform vec3 uRead, uWrite; uniform float uWidth, uTime;
out vec2 vq; out vec4 vc;
vec3 bez(vec3 a, vec3 b, vec3 c, vec3 d, float t) { float s = 1. - t; return s*s*s*a + 3.*s*s*t*b + 3.*s*t*t*c + t*t*t*d; }
vec3 path(vec3 a, float mode, float u, vec2 r) {
  float L = ${(LENGTH / 2 + 1).toFixed(1)}; vec2 yz = r * ${(SIDE * 0.42).toFixed(2)};
  vec3 e = vec3(-L, yz), x = vec3(L, yz * .8);
  a += vec3(0., r * .12);
  if (mode < 1.5) return u < .45 ? bez(a, a + vec3(3., 0., 0.), e - vec3(3., 0., 0.), e, u / .45) : mix(e, x, (u - .45) / .55);
  if (u < .22) return bez(a, a + vec3(3., 0., 0.), e - vec3(3., 0., 0.), e, u / .22);
  if (u < .5) return mix(e, x, (u - .22) / .28);
  float side = seed.x < 1.5 ? 1. : -1., swing = (seed.x == 0. || seed.x == 3. ? 1. : .55) + r.x * .1;
  vec3 out_ = vec3(5., side * 6.4 * swing, r.y * 1.6 + 1.5);
  return bez(x, x + out_, a + vec3(7., side * 5.6 * swing, r.y * 1.6 + 1.5), a, (u - .5) / .5);
}
void main() {
  int i = int(seed.x); vec4 s = uSlot[i]; vec3 ph = uPhase[i];
  float u = fract(seed.y + ph.x), len = s.w < 1.5 ? .05 : .04;
  float on = s.w > .5 && fract(seed.y * 61.7 + seed.z) < ph.y ? 1. : 0.;
  vec3 a = view(path(s.xyz, s.w, u, seed.zw)), b = view(path(s.xyz, s.w, max(u - len, 0.), seed.zw));
  vec2 pa = screen(a), pb = screen(b), d = pa - pb; float l = max(length(d), .001); d /= l;
  float w = uWidth * clamp(uFocal / a.z / 34., .5, 1.8);
  vec2 p = mix(pb, pa, q.y * .5 + .5) + (vec2(-d.y, d.x) * q.x + d * q.y) * w * 3.;
  gl_Position = on > 0. && a.z > .5 ? clip(p) : vec4(2., 2., 2., 1.);
  float ends = smoothstep(0., .05, u) * (s.w < 1.5 ? 1. - smoothstep(.7, 1., u) : 1. - smoothstep(.93, 1., u) * .9);
  float back = s.w > 1.5 ? mix(1., .5, smoothstep(.5, .62, u)) : 1.;
  vq = q; vc = vec4(s.w < 1.5 ? uRead : uWrite, ends * back * ph.z);
}`
const STREAK_FS = `#version 300 es
precision highp float; in vec2 vq; in vec4 vc; out vec4 o; uniform float uLight;
void main() {
  float x = abs(vq.x), t = vq.y * .5 + .5, taper = t * t * (1. - smoothstep(.86, 1., t));
  float core = exp(-x * x * 40.), glow = exp(-x * x * 6.) * .42 * (1. - uLight * .6);
  float a = (core + glow) * taper * vc.a;
  o = vec4(mix(vc.rgb, vec3(1.), core * .45 * (1. - uLight)) * a, a * mix(.3, 1., uLight));
}`

const LINE_VS = `${COMMON}
layout(location=0) in vec4 p; uniform float uSpin; out float va;   // xyz, strength (negative: turns with uSpin)
void main() {
  vec3 w = p.xyz; if (p.w < 0.) { float c = cos(uSpin), s = sin(uSpin); if (w.x > 0.) s = -s; w.yz = mat2(c, s, -s, c) * w.yz; }
  vec3 v = view(w); gl_Position = v.z > .5 ? clip(screen(v)) : vec4(2., 2., 2., 1.);
  va = abs(p.w) * clamp(1.7 - length(w.xz) / 15., 0., 1.);
}`
const LINE_FS = `#version 300 es
precision highp float; in float va; out vec4 o; uniform vec3 uColor;
void main() { o = vec4(uColor * va, va); }`

/** Floor grid, plate frames and the two turning rings where tokens enter and leave. */
function lines(): Float32Array {
  const v: number[] = [], h = SIDE / 2 + 0.12, floor = -SIDE / 2 - 1.1
  const seg = (a: V3, b: V3, s: number) => v.push(...a, s, ...b, s)
  // long lines are cut in pieces, because their fading is worked out at the ends
  for (let i = -20; i <= 20; i += 2) for (let j = -20; j < 20; j += 2) { seg([i, floor, j], [i, floor, j + 2], 0.5); seg([j, floor, i], [j + 2, floor, i], 0.5) }
  for (let i = 0; i < PLATES; i++) {
    const x = plateX(i), c: V3[] = [[x, -h, -h], [x, h, -h], [x, h, h], [x, -h, h]]
    c.forEach((p, n) => seg(p, c[(n + 1) % 4], 0.55))
  }
  for (const [x, r] of [[-LENGTH / 2 - 1, SIDE * 0.72], [LENGTH / 2 + 1, SIDE * 0.72]] as const) {
    const at = (a: number, q: number): V3 => [x, Math.cos(a) * q, Math.sin(a) * q], step = Math.PI / 48
    for (let i = 0; i < 96; i++) {
      if (i % 32 < 26) seg(at(i * step, r), at((i + 1) * step, r), -1)
      if (i % 4 === 0) seg(at(i * step, r + 0.14), at(i * step, r + (i % 16 ? 0.26 : 0.42)), -0.8)
      seg(at(i * step, r - 0.2), at((i + 1) * step, r - 0.2), 0.35)
    }
  }
  return new Float32Array(v)
}
const plateX = (i: number) => (i / (PLATES - 1) - 0.5) * LENGTH

/** Places for n samples: square plates, filled row by row. */
export function cells(n: number): { side: number; at: V3[] } {
  const side = Math.max(1, Math.ceil(Math.sqrt(n / PLATES))), step = SIDE / side, mid = (side - 1) / 2
  return { side, at: Array.from({ length: n }, (_, i): V3 => [plateX(Math.min(PLATES - 1, Math.floor(i / (side * side)))), (mid - (Math.floor(i / side) % side)) * step, ((i % side) - mid) * step]) }
}

export function createScene(canvas: HTMLCanvasElement, layout: () => Layout, still: boolean): Scene | null {
  const gl = canvas.getContext("webgl2", { alpha: true, premultipliedAlpha: true, antialias: true, depth: false, powerPreference: "low-power" })
  if (!gl) return null
  const program = (vs: string, fs: string) => {
    const p = gl.createProgram()
    for (const [kind, src] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]] as const) {
      const s = gl.createShader(kind)!
      gl.shaderSource(s, src); gl.compileShader(s)
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS) && !gl.isContextLost()) throw new Error(gl.getShaderInfoLog(s) ?? "shader")
      gl.attachShader(p, s)
    }
    gl.linkProgram(p)
    const at = new Map<string, WebGLUniformLocation | null>()
    return { p, u: (n: string) => { if (!at.has(n)) at.set(n, gl.getUniformLocation(p, n)); return at.get(n)! } }
  }
  const cell = program(CELL_VS, CELL_FS), streak = program(STREAK_VS, STREAK_FS), line = program(LINE_VS, LINE_FS)
  const buffer = (data: Float32Array | null, usage: number = gl.STATIC_DRAW) => { const b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b); if (data) gl.bufferData(gl.ARRAY_BUFFER, data, usage); return b }
  const attr = (b: WebGLBuffer | null, loc: number, size: number, each: number) => { gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 0, 0); gl.vertexAttribDivisor(loc, each) }
  const quad = buffer(new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]))

  const cellVao = gl.createVertexArray(), cellAt = buffer(null), cellState = buffer(null)
  gl.bindVertexArray(cellVao); attr(quad, 0, 2, 0); attr(cellAt, 1, 3, 1); attr(cellState, 2, 2, 1)

  let rnd = 7
  const random = () => (rnd = (rnd * 16807) % 2147483647) / 2147483647
  const seeds = new Float32Array(SLOTS * STREAKS * 4)
  for (let i = 0; i < SLOTS * STREAKS; i++) { const a = random() * 6.283, r = Math.sqrt(random()); seeds.set([Math.floor(i / STREAKS), (i % STREAKS) / STREAKS + random() / STREAKS, Math.cos(a) * r, Math.sin(a) * r], i * 4) }
  const streakVao = gl.createVertexArray(); gl.bindVertexArray(streakVao); attr(quad, 0, 2, 0); attr(buffer(seeds), 1, 4, 1)

  const lineData = lines(), lineVao = gl.createVertexArray(); gl.bindVertexArray(lineVao); attr(buffer(lineData), 0, 4, 0)

  let data: SceneData = { tier: [], heat: [], streams: [], live: false }, count = 0, state = new Float32Array(0), side = 1
  let colours: Record<string, V3> = {}, light = false
  const phase = new Float32Array(SLOTS * 3), slot = new Float32Array(SLOTS * 4)
  let live = 0, turn = 0, raf = 0, last = 0, place = layout(), placed = 0
  let yaw = 0, pitch = 0, toYaw = 0, toPitch = 0

  const theme = () => {
    const c = document.createElement("canvas").getContext("2d", { willReadFrequently: true }), css = getComputedStyle(canvas)
    c!.canvas.width = c!.canvas.height = 1
    colours = Object.fromEntries(["ember", "read", "gpu0", "gpu1", "ram", "err", "fg-3"].map((n) => {
      c!.fillStyle = css.getPropertyValue(`--${n}`); c!.fillRect(0, 0, 1, 1)
      const [r, g, b] = c!.getImageData(0, 0, 1, 1).data
      return [n, [r / 255, g / 255, b / 255] as V3]
    }))
    light = css.colorScheme.includes("light")
    if (still) draw(performance.now())
  }

  function draw(now: number) {
    const dt = Math.min(0.1, (now - last) / 1000 || 0); last = now
    if (now - placed > 250 || still) { place = layout(); placed = now }
    const w = canvas.clientWidth, h = canvas.clientHeight, dpr = Math.min(1.75, devicePixelRatio || 1)
    if (!w || !h || !gl) return
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) { canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr) }
    const ease = still ? 1 : 1 - Math.exp(-dt * 3.5)
    live += ((data.live ? 1 : 0) - live) * ease
    yaw += (toYaw - yaw) * ease; pitch += (toPitch - pitch) * ease
    turn += dt * (0.12 + 0.5 * Math.max(0, ...data.streams.map((s) => (s.mode === "off" ? 0 : s.rate))))

    // the camera turns around the plates; near and far stay the same size on every screen
    const y = -0.62 + yaw + (still ? 0 : Math.sin(now / 9000) * 0.1), p = 0.34 + pitch + (still ? 0 : Math.sin(now / 13000) * 0.03), D = 20
    const eye: V3 = [Math.sin(y) * Math.cos(p) * D, Math.sin(p) * D, Math.cos(y) * Math.cos(p) * D]
    const fwd: V3 = [-eye[0] / D, -eye[1] / D, -eye[2] / D], right: V3 = [Math.cos(y), 0, -Math.sin(y)]
    const up: V3 = [right[1] * fwd[2] - right[2] * fwd[1], right[2] * fwd[0] - right[0] * fwd[2], right[0] * fwd[1] - right[1] * fwd[0]]
    const { stage } = place, focal = D * Math.min(stage.w / 13.5, stage.h / 9.2), cx = stage.x + stage.w / 2, cy = stage.y + stage.h / 2

    for (let i = 0; i < SLOTS; i++) {
      const s = data.streams[i], a = place.slots[i], on = s && s.mode !== "off" && a, k = i * 3
      phase[k + 2] += ((on ? 1 : 0) - phase[k + 2]) * ease
      if (on) { slot[i * 4 + 3] = s.mode === "read" ? 1 : 2; phase[k + 1] = 0.3 + 0.7 * s.rate } else if (phase[k + 2] < 0.02) slot[i * 4 + 3] = 0
      phase[k] = (phase[k] + dt * (slot[i * 4 + 3] === 1 ? 0.16 + 0.24 * (s?.rate ?? 0) : 0.05 + 0.13 * (s?.rate ?? 0))) % 100
      if (a) { const X = ((a.x - cx) / focal) * D, Y = (-(a.y - cy) / focal) * D; for (let n = 0; n < 3; n++) slot[i * 4 + n] = right[n] * X + up[n] * Y }
    }
    for (let i = 0; i < count; i++) { state[i * 2] = data.tier[i] ?? 0; state[i * 2 + 1] += ((data.heat[i] ?? 0) - state[i * 2 + 1]) * ease }

    gl.viewport(0, 0, canvas.width, canvas.height); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT)
    gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, light ? gl.ONE_MINUS_SRC_ALPHA : gl.ONE)
    const use = (g: typeof cell) => {
      gl.useProgram(g.p)
      gl.uniform3fv(g.u("uEye"), eye); gl.uniform3fv(g.u("uRight"), right); gl.uniform3fv(g.u("uUp"), up); gl.uniform3fv(g.u("uFwd"), fwd)
      gl.uniform2f(g.u("uCentre"), cx, cy); gl.uniform2f(g.u("uSize"), w, h); gl.uniform1f(g.u("uFocal"), focal); gl.uniform1f(g.u("uLight"), light ? 1 : 0)
      gl.uniform4fv(g.u("uSlot"), slot); gl.uniform3fv(g.u("uPhase"), phase)
      gl.uniform3fv(g.u("uRead"), colours.read); gl.uniform3fv(g.u("uWrite"), colours.ember)
    }
    use(line)
    const dim = light ? 0.2 : 0.4
    gl.uniform3f(line.u("uColor"), ...(colours["fg-3"].map((v) => v * dim) as V3)); gl.uniform1f(line.u("uSpin"), turn)
    gl.bindVertexArray(lineVao); gl.drawArrays(gl.LINES, 0, lineData.length / 4)
    if (count) {
      use(cell)
      gl.uniform1f(cell.u("uCell"), (SIDE / side) * 0.8); gl.uniform1f(cell.u("uLive"), live); gl.uniform1f(cell.u("uFocalZ"), D)
      gl.uniform3fv(cell.u("uTier"), [colours.gpu0, colours.gpu1, colours.ram, colours.err].flat())
      gl.bindBuffer(gl.ARRAY_BUFFER, cellState); gl.bufferData(gl.ARRAY_BUFFER, state, gl.DYNAMIC_DRAW)
      gl.bindVertexArray(cellVao); gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, count)
    }
    use(streak); gl.uniform1f(streak.u("uWidth"), light ? 1.7 : 2)
    gl.bindVertexArray(streakVao); gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, SLOTS * STREAKS)
  }

  // turn it by dragging; it swings back when let go
  let from: { x: number; y: number } | null = null
  const down = (e: PointerEvent) => { if (e.pointerType === "touch") return; from = { x: e.clientX, y: e.clientY }; canvas.setPointerCapture(e.pointerId) }
  const move = (e: PointerEvent) => { if (from) { toYaw = (from.x - e.clientX) / 220; toPitch = Math.max(-0.3, Math.min(0.9, (e.clientY - from.y) / 260)) } }
  const release = () => { from = null; toYaw = toPitch = 0 }
  if (!still) { canvas.addEventListener("pointerdown", down); canvas.addEventListener("pointermove", move); canvas.addEventListener("pointerup", release); canvas.addEventListener("pointercancel", release) }

  theme()
  const loop = (now: number) => { raf = requestAnimationFrame(loop); draw(now) }
  if (!still) raf = requestAnimationFrame(loop)

  return {
    theme,
    update(d) {
      data = d
      if (d.tier.length !== count) {
        count = d.tier.length; const c = cells(count); side = c.side
        state = new Float32Array(count * 2)
        gl.bindBuffer(gl.ARRAY_BUFFER, cellAt); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(c.at.flat()), gl.STATIC_DRAW)
      }
      if (still) draw(performance.now())
    },
    destroy() {
      cancelAnimationFrame(raf)
      canvas.removeEventListener("pointerdown", down); canvas.removeEventListener("pointermove", move); canvas.removeEventListener("pointerup", release); canvas.removeEventListener("pointercancel", release)
      gl.getExtension("WEBGL_lose_context")?.loseContext()
    },
  }
}
