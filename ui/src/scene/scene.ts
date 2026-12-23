/**
 * The engine drawn in 3D from its live readings (WebGL 2, no library). The sampled experts are glass blocks standing apart in
 * a matrix, one square a layer, first layer at the left: the colour is the place an expert lives in; the more it was used lately,
 * the brighter and denser its block. The matrix is a pipe for the wind: strands in the colours of the slots at work are drawn in
 * from the left, run between the blocks and leave at the right; many and broad while a slot reads, fine while it writes, a stray
 * one now and then when nothing runs. A strand always finishes its flight, and all else moves to its new value over a second or
 * so: nothing appears, stops or jumps.
 *
 * While a LoRA is trained, its two small matrices wind around the pipe as a double coil with a pair of beads at each layer, bright as
 * far as the steps are done. A wave runs forward through the layers and a stronger one back, as in a training step; the experts,
 * which are not trained, stand back. The coil winds up when training starts and fades when it ends.
 */
export interface Stream { mode: "off" | "read" | "write"; /** 0..1, how dense and how fast */ rate: number }
/** `start`: the trainer is loading. `learn`: steps are made. `test`: the result is tried, forward only. `rest`: paused. */
export interface Training { mode: "start" | "learn" | "test" | "rest"; /** 0..1, how much is done */ done: number }
export interface SceneData { tier: readonly number[]; heat: readonly number[]; streams: readonly Stream[]; live: boolean; training: Training | null }
/** The free area of the canvas to centre the picture in, in pixels. `calm`: behind a page that is read, at half the frames. `snap`: follow at once. */
export interface Layout { x: number; y: number; w: number; h: number; calm: boolean; snap: boolean }
export interface Scene { update(d: SceneData): void; theme(): void; destroy(): void }

export const SLOTS = 8
const STRANDS = 110, BENDS = 24, LAYERS = 16, LENGTH = 10.5, SIDE = 4.4, THICK = 0.36
const COIL = 240, FORWARD = 2.2, BACK = 2.8, REST = 0.9   // pieces of a coil; seconds of a pass
type V3 = [number, number, number]

const COMMON = `#version 300 es
precision highp float;
uniform vec3 uEye, uRight, uUp, uFwd; uniform vec2 uCentre, uSize; uniform float uFocal;
vec3 view(vec3 p) { p -= uEye; return vec3(dot(p, uRight), dot(p, uUp), dot(p, uFwd)); }
vec2 screen(vec3 v) { return uCentre + uFocal * vec2(v.x, -v.y) / max(v.z, .5); }
vec4 clip(vec2 px, float z) { return vec4(px.x / uSize.x * 2. - 1., 1. - px.y / uSize.y * 2., 1.05 - 4.1 / z, 1.) * z; }   // near 2, far 80
const vec4 OUT = vec4(2., 2., 2., 1.);
const int N = ${SLOTS}; uniform vec2 uSlot[N]; uniform vec3 uHue[N];   // slot: phase and strength of its pulse through the blocks
uniform vec3 uPass, uLearn;   // training: where its wave is, how strong, which way it runs; its colour
float pass(float x) { float d = (x - uPass.x) * uPass.z; return exp(-d * d * (d > 0. ? 7. : .9)) * uPass.y; }
`
const BLOCK_VS = `${COMMON}
layout(location=0) in vec3 corner; layout(location=1) in vec3 normal; layout(location=2) in vec3 at; layout(location=3) in vec4 look;   // colour, heat
uniform vec3 uHalf; uniform float uLive;
out vec3 vl, vn, vw; flat out vec4 vc; flat out vec4 vg;
void main() {
  // the wave of each slot at work: a steep front and a longer tail, layer after layer; what it reaches swells and takes its colour
  float x = at.x / ${LENGTH.toFixed(1)} + .5, sum = 0., top = 0.; vec3 tint = vec3(0.);
  for (int i = 0; i < N; i++) {
    float d = x - fract(uSlot[i].x + float(i) * .27) * 1.8 + .4, g = exp(-d * d * (d > 0. ? 420. : 90.)) * uSlot[i].y;
    sum += g; top = max(top, g); tint += g * uHue[i];
  }
  float t = pass(at.x); sum += t; top = max(top, t); tint += t * uLearn;
  vec3 w = at + corner * uHalf * (1. + .38 * top), v = view(w); gl_Position = clip(screen(v), v.z); vl = corner; vn = normal; vw = w;
  vec3 c = look.rgb; c = mix(vec3(dot(c, vec3(.33))), c, .2 + .8 * uLive);
  vc = vec4(c, (.1 + .9 * pow(look.a, 1.2)) * (.2 + .8 * uLive)); vg = vec4(tint / max(sum, 1e-3), top);
}`
const BLOCK_FS = `#version 300 es
precision highp float; in vec3 vl, vn, vw; flat in vec4 vc; flat in vec4 vg; out vec4 o; uniform float uLight; uniform vec3 uEye;
void main() {
  vec3 n = normalize(vn), e = normalize(uEye - vw); if (dot(n, e) < 0.) discard;
  vec3 l = normalize(vec3(-.35, .85, .5));
  float lit = max(dot(n, l), 0.), rim = pow(1. - max(dot(n, e), 0.), 3.), spec = pow(max(dot(reflect(-l, n), e), 0.), 24.);
  vec3 q = abs(vl) * (1. - abs(n)); float m = max(q.x, max(q.y, q.z)), aa = fwidth(m), edge = smoothstep(.88 - aa, .91 + aa, m);
  vec3 hue = mix(vc.rgb, vg.rgb, min(1., vg.a * 1.1)); float glow = mix(vc.a, .85, vg.a);
  vec3 dark = hue * (.16 + .32 * lit + .16 * rim) + spec * .12 + hue * glow * (.5 + .4 * lit) + edge * hue * (.4 + .7 * glow);
  vec3 pale = mix(vec3(.97), hue, .22 + .7 * min(glow, 1.)) * (.74 + .3 * lit) - edge * .1 * (1. - hue);
  float a = mix(.22 + .5 * min(glow, 1.), .3 + .55 * min(glow, 1.), uLight) + .3 * rim + .28 * edge;
  // premultiplied; on the dark page the glow comes on top of what the block covers
  o = vec4(mix(dark, pale, uLight) * a + hue * glow * .3 * (1. - uLight), a);
}`

const WIND_VS = `${COMMON}
layout(location=0) in vec2 q; layout(location=1) in vec4 seed; layout(location=2) in vec3 fly;
// q: side, place along the strand; seed: slot, lane in the pipe, chance; fly: how far its head is, its length, its breadth
uniform vec3 uGust[6]; uniform float uWidth, uTime;
out vec2 vq; out vec4 vc;
float pipe(float x) { return smoothstep(-19., -6., x) * (1. - smoothstep(6., 21., x)); }
vec3 path(float u) {
  float x = mix(-25., 25., u), in_ = pipe(x), out_ = 1. - in_, g = seed.w * 6.283;
  // far out it comes from all around and turns; the mouth of the pipe gathers it into its lane
  float a = atan(seed.y, seed.z) + out_ * (x < 0. ? 1.5 : -.9) + sin(x * .22 + uTime * .25 + g) * .35 * out_, r = (x < 0. ? 5. : 3.6) + 5. * fract(seed.w * 7.7);
  vec2 far = vec2(sin(a) * .8, cos(a)) * r + vec2(sin(x * .35 + uTime * .4 + g), cos(x * .3 - uTime * .3 + g)) * .8;
  return vec3(x, mix(far, seed.yz + vec2(sin(x * 1.3 - uTime + g), cos(x * 1.1 + g)) * .035, in_));
}
void main() {
  int i = int(seed.x); float u = clamp(fly.x - fly.y * (1. - q.y), 0., 1.);
  vec3 w = path(u), v = view(w), v2 = view(path(u + .004)); vec2 p = screen(v), d = screen(v2) - p;
  d /= max(length(d), .001);
  float wide = uWidth * fly.z * clamp(uFocal / max(v.z, .5) / 34., .7, 2.4);
  gl_Position = fly.y > 0. && v.z > 2. ? clip(p + vec2(-d.y, d.x) * q.x * wide * 3., v.z) : OUT;
  // most strands have the slot's colour; some pick up the others
  vec3 c = mix(uHue[i], uGust[int(seed.w * 5.99)], fract(seed.w * 13.) > .6 ? .7 : .08);
  vq = q; vc = vec4(c, smoothstep(0., .1, u) * (1. - smoothstep(.85, 1., u)) * (.45 + .55 * fract(seed.w * 3.3)) * mix(1., .7, pipe(w.x)));
}`
const WIND_FS = `#version 300 es
precision highp float; in vec2 vq; in vec4 vc; out vec4 o; uniform float uLight;
void main() {
  float x = abs(vq.x), t = vq.y, taper = smoothstep(0., .6, t) * (1. - smoothstep(.75, 1., t));
  float core = exp(-x * x * 40.), glow = exp(-x * x * 6.) * .4 * (1. - uLight * .5), a = (core + glow) * taper * vc.a;
  o = vec4(mix(vc.rgb, vec3(1.), core * .25 * (1. - uLight)) * a, a * uLight);
}`

// the coil: strand 0 and 1, half a turn apart; `uWound` is how far it is wound up, `uDone` how far the steps are
const COIL_AT = `
uniform float uWound, uDone, uShow, uSpin, uFace; out vec4 vc; out float vf;
vec3 coil(float t, float strand) { float a = t * 25.13 + strand * 3.1416 + uSpin; return vec3((t - .5) * ${(LENGTH + 1.8).toFixed(1)}, cos(a) * ${(SIDE * 0.735).toFixed(3)}, sin(a) * ${(SIDE * 0.735).toFixed(3)}); }
float depth(vec3 w) { return dot(vec3(0., w.yz), uFwd); }   // below 0: in front of the pipe
float lit(float t) { return (1. - smoothstep(uDone - .004, uDone + .004, t)) * step(.001, uDone); }
float tip(float t, float at, float k) { float d = (t - at) * k; return exp(-d * d); }
`
const COIL_VS = `${COMMON}${COIL_AT}
layout(location=0) in vec2 q; uniform float uWidth; out float vx;
void main() {
  float t = q.y, s = float(gl_InstanceID); vec3 w = coil(t, s), v = view(w); vec2 p = screen(v), d = screen(view(coil(t + .002, s))) - p;
  d /= max(length(d), .001); vf = depth(w); vx = q.x;
  // the end that is being wound shines, and later the place the steps have reached
  float head = tip(t, uWound, 60.) * (1. - smoothstep(.97, 1.05, uWound)), mark = tip(t, uDone, 90.) * step(.001, uDone), wave = pass(w.x);
  gl_Position = clip(p + vec2(-d.y, d.x) * q.x * uWidth * 3. * (1. + .5 * wave + head + .8 * mark), v.z);
  vc = vec4(mix(uLearn, vec3(1.), .35 * max(head, mark)), uShow * (1. - smoothstep(uWound, uWound + .01, t)) * min(1.6, .2 + .55 * lit(t) + .6 * wave + head + .7 * mark));
}`
const COIL_FS = `#version 300 es
precision highp float; in vec4 vc; in float vf, vx; out vec4 o; uniform float uLight, uFace;
void main() {
  if (vf * uFace < 0.) discard;
  float x = vx * vx, a = (exp(-x * 40.) + exp(-x * 6.) * .35 * (1. - uLight * .5)) * vc.a * (uFace > 0. ? .6 : 1.);
  a = mix(a, min(a, 1.), uLight); o = vec4(vc.rgb * a, a * uLight);
}`
const BEAD_VS = `${COMMON}${COIL_AT}
uniform float uDpr; out float vx;
void main() {
  // each layer has a bead on either strand
  float layer = float(gl_VertexID / 2), x = (layer / ${(LAYERS - 1).toFixed(1)} - .5) * ${LENGTH.toFixed(1)}, t = x / ${(LENGTH + 1.8).toFixed(1)} + .5;
  vec3 w = coil(t, float(gl_VertexID % 2)), v = view(w); float wave = pass(x); vf = depth(w); vx = 0.;
  gl_Position = clip(screen(v), v.z); gl_PointSize = uDpr * uFocal / max(v.z, .5) * (.3 + .3 * wave);
  vc = vec4(mix(uLearn, vec3(1.), .3 * wave), uShow * step(t, uWound) * (.35 + .4 * lit(t) + .6 * wave));
}`
const BEAD_FS = `#version 300 es
precision highp float; in vec4 vc; in float vf, vx; out vec4 o; uniform float uLight, uFace;
void main() {
  if (vf * uFace < 0.) discard;
  vec2 p = gl_PointCoord * 2. - 1.; float r = dot(p, p), a = min(1., (exp(-r * 14.) * 1.4 + exp(-r * 4.) * .35 * (1. - smoothstep(.7, 1., r))) * vc.a * (uFace > 0. ? .6 : 1.));
  o = vec4(vc.rgb * a, a * uLight);
}`

const LINE_VS = `${COMMON}
layout(location=0) in vec4 p; uniform float uSpin; out float va;   // xyz, strength (negative: turns with uSpin)
void main() {
  vec3 w = p.xyz; if (p.w < 0.) { float c = cos(uSpin), s = sin(uSpin); if (w.x > 0.) s = -s; w.yz = mat2(c, s, -s, c) * w.yz; }
  vec3 v = view(w); gl_Position = v.z > .5 ? clip(screen(v), v.z) : OUT;
  va = abs(p.w) * clamp(1.7 - length(w.xz) / 15., 0., 1.);
}`
const LINE_FS = `#version 300 es
precision highp float; in float va; out vec4 o; uniform vec3 uColor; uniform float uAlpha, uLight;
void main() { o = vec4(uColor, uLight) * va * uAlpha; }`

const layerX = (i: number) => (i / (LAYERS - 1) - 0.5) * LENGTH

/** Places for n samples: square slabs, filled row by row. */
export function blocks(n: number): { side: number; at: V3[] } {
  const side = Math.max(1, Math.ceil(Math.sqrt(n / LAYERS))), step = SIDE / side, mid = (side - 1) / 2
  return { side, at: Array.from({ length: n }, (_, i): V3 => [layerX(Math.min(LAYERS - 1, Math.floor(i / (side * side)))), (mid - (Math.floor(i / side) % side)) * step, ((i % side) - mid) * step]) }
}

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
  const v: number[] = [], floor = -SIDE / 2 - 1.1
  const seg = (a: V3, b: V3, s: number) => v.push(...a, s, ...b, s)
  // long lines are cut in pieces, because their fading is worked out at the ends
  for (let i = -20; i <= 20; i += 2) for (let j = -20; j < 20; j += 2) { seg([i, floor, j], [i, floor, j + 2], 0.5); seg([j, floor, i], [j + 2, floor, i], 0.5) }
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

/** The wave of a training step at a time: forward from left to right, then back and stronger, then a short rest. */
export function trainingPass(mode: Training["mode"], seconds: number): [x: number, strength: number, way: number] {
  if (mode === "rest") return [0, 0, 1]
  const back = mode === "learn", at = seconds % (FORWARD + (back ? BACK : 0) + REST), far = LENGTH / 2 + 2.5
  if (at < FORWARD) return [far * (2 * at / FORWARD - 1), back ? 0.45 : 0.6, 1]
  if (back && at < FORWARD + BACK) return [far * (1 - 2 * (at - FORWARD) / BACK), 0.95, -1]
  return [far, 0, 1]
}

export function createScene(canvas: HTMLCanvasElement, layout: () => Layout, still: boolean): Scene | null {
  // opaque, on the page's own colour: on a see-through canvas some systems cut off light that covers nothing
  const gl = canvas.getContext("webgl2", { alpha: false, antialias: true, depth: false, powerPreference: "low-power" })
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
  const block = program(BLOCK_VS, BLOCK_FS), wind = program(WIND_VS, WIND_FS), line = program(LINE_VS, LINE_FS), coil = program(COIL_VS, COIL_FS), bead = program(BEAD_VS, BEAD_FS)
  const buffer = (data?: Float32Array) => { const b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b); if (data) gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW); return b }
  const attr = (b: WebGLBuffer | null, loc: number, size: number, each: number, stride = 0, offset = 0) => { gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, size, gl.FLOAT, false, stride, offset); gl.vertexAttribDivisor(loc, each) }
  const vao = (fill: () => void) => { const v = gl.createVertexArray(); gl.bindVertexArray(v); fill(); return v }

  // glass has to be drawn from far to near; seen from the left and above that is the last expert first
  const box = buffer(cube()), blockAt = buffer(), blockState = buffer()
  const blockVao = vao(() => { attr(box, 0, 3, 0, 24); attr(box, 1, 3, 0, 24, 12); attr(blockAt, 2, 3, 1); attr(blockState, 3, 4, 1) })

  let rnd = 7
  const random = () => (rnd = (rnd * 16807) % 2147483647) / 2147483647
  const seeds = new Float32Array(SLOTS * STRANDS * 4), fly = new Float32Array(SLOTS * STRANDS * 3), pace = new Float32Array(SLOTS * STRANDS)
  for (let i = 0; i < SLOTS * STRANDS; i++) {
    // a lane between two rows of blocks, or between two columns
    const gap = (Math.floor(random() * 7) / 6 - 0.5 + (random() - 0.5) * 0.03) * SIDE, free = (random() - 0.5) * SIDE
    seeds.set([Math.floor(i / STRANDS), ...(i % 2 ? [gap, free] : [free, gap]), random()], i * 4)
  }
  const flyAt = buffer()
  const ribbon = new Float32Array(Array.from({ length: BENDS + 1 }, (_, i) => [-1, i / BENDS, 1, i / BENDS]).flat())
  const windVao = vao(() => { attr(buffer(ribbon), 0, 2, 0); attr(buffer(seeds), 1, 4, 1); attr(flyAt, 2, 3, 1) })
  const lineData = lines(), lineVao = vao(() => attr(buffer(lineData.data), 0, 4, 0))
  const coilVao = vao(() => attr(buffer(new Float32Array(Array.from({ length: COIL + 1 }, (_, i) => [-1, i / COIL, 1, i / COIL]).flat())), 0, 2, 0)), beadVao = vao(() => {})

  let data: SceneData = { tier: [], heat: [], streams: [], live: false, training: null }, count = 0, state = new Float32Array(0), side = 1
  let colours: Record<string, V3> = {}, light = false, hues: number[] = []
  const pulse = new Float32Array(SLOTS * 2), due = new Float32Array(SLOTS), pick = new Uint16Array(SLOTS)
  let place: Layout | null = null, calmSince = 0, spin = 0.12
  let live = still ? 1 : 0, turn = 0, raf = 0, last = 0, time = 40
  let shown = 0, wound = 0, done = 0, step = 0, strength = 0   // training: how visible, how far wound up, how far done, the time in its pass
  let yaw = 0, pitch = 0, toYaw = 0, toPitch = 0

  const theme = () => {
    const c = document.createElement("canvas").getContext("2d", { willReadFrequently: true })!, css = getComputedStyle(canvas)
    c.canvas.width = c.canvas.height = 1
    colours = Object.fromEntries(["s0", "s1", "s2", "s3", "gpu0", "gpu1", "ram", "err", "ok", "fg-3", "bg"].map((n) => {
      c.fillStyle = css.getPropertyValue(`--${n}`); c.fillRect(0, 0, 1, 1)
      const [r, g, b] = c.getImageData(0, 0, 1, 1).data
      return [n, [r / 255, g / 255, b / 255] as V3]
    }))
    hues = Array.from({ length: SLOTS }, (_, i) => colours[`s${i % 4}`]).flat()
    state.fill(-1)   // take the new colours at once
    light = css.colorScheme.includes("light")
    if (still) draw(performance.now())
  }

  function draw(now: number) {
    const dt = Math.min(0.05, (now - last) / 1000 || 0), to = layout(), w = canvas.clientWidth, h = canvas.clientHeight, dpr = Math.min(1.5, devicePixelRatio || 1)
    last = now
    if (!w || !h || !gl) return
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) { canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr) }
    const toward = (speed: number) => (still ? 1 : 1 - Math.exp(-dt * speed)), slow = toward(1.3), quick = toward(6)
    const from: Layout = !place || to.snap || still ? to : place
    place = { ...to, x: from.x + (to.x - from.x) * quick, y: from.y + (to.y - from.y) * quick, w: from.w + (to.w - from.w) * quick, h: from.h + (to.h - from.h) * quick }
    if (!to.calm) calmSince = 0
    else calmSince ||= now
    time += dt
    live += ((data.live ? 1 : 0) - live) * slow
    yaw += (toYaw - yaw) * toward(3.5); pitch += (toPitch - pitch) * toward(3.5)
    spin += (0.12 + 0.5 * Math.max(data.training && data.training.mode !== "rest" ? 0.35 : 0, ...data.streams.map((s) => (s.mode === "off" ? 0 : s.rate))) - spin) * slow
    turn += dt * spin

    // training: the coil winds up in some three seconds and only then shows the steps and the passes; at the end it fades as it is
    const train = data.live ? data.training : null
    shown += ((train ? 1 : 0) - shown) * toward(train ? 4 : 1.3)
    if (!train && shown < 0.01) shown = wound = done = step = 0
    if (train) {
      wound = still ? 1.06 : Math.min(1.06, wound + dt * 0.36)
      if (wound > 1.05) { done += (train.done - done) * slow; if (!still) step += dt }
    }
    const [passX, passTop, way] = trainingPass(!train || still ? "rest" : train.mode, step)
    strength += ((wound > 1.05 ? passTop : 0) - strength) * toward(5)

    // the camera sways around the slabs; their size follows the free area
    const y = -0.62 + yaw + (still ? 0 : Math.sin(now / 9000) * 0.1), p = 0.36 + pitch + (still ? 0 : Math.sin(now / 13000) * 0.03), D = 20
    const eye: V3 = [Math.sin(y) * Math.cos(p) * D, Math.sin(p) * D, Math.cos(y) * Math.cos(p) * D]
    const fwd: V3 = [-eye[0] / D, -eye[1] / D, -eye[2] / D], right: V3 = [Math.cos(y), 0, -Math.sin(y)]
    const up: V3 = [right[1] * fwd[2] - right[2] * fwd[1], right[2] * fwd[0] - right[0] * fwd[2], right[0] * fwd[1] - right[1] * fwd[0]]
    const focal = D * Math.min(place.w / 13.5, place.h / 9.2)

    for (let i = 0; i < SLOTS; i++) {
      const s = data.streams[i], on = !!s && s.mode !== "off", read = s?.mode === "read"
      pulse[i * 2] = (pulse[i * 2] + dt * 0.16) % 100
      pulse[i * 2 + 1] += ((on ? 0.45 + 0.55 * s.rate : 0) - pulse[i * 2 + 1]) * slow
      // how many strands should be under way, and so how often one sets off
      const many = on ? STRANDS * (read ? 0.6 + 0.4 * s.rate : 0.35 + 0.4 * s.rate) : s && data.live ? 1.5 : 0, speed = read ? 0.27 : on ? 0.2 : 0.13
      due[i] = Math.min(6, due[i] + dt * many * speed)
      for (let n = 0; n < STRANDS; n++) {
        const k = i * STRANDS + n, f = k * 3
        if (still) { fly.set([seeds[k * 4 + 3] * 1.1, n < many ? 0.12 : 0, 1], f); continue }
        if (!fly[f + 1]) continue
        fly[f] += dt * pace[k]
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

    gl.viewport(0, 0, canvas.width, canvas.height); gl.clearColor(...colours.bg, 1)
    gl.clear(gl.COLOR_BUFFER_BIT); gl.disable(gl.DEPTH_TEST); gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA)
    const cx = place.x + place.w / 2, cy = place.y + place.h / 2
    const use = (g: typeof block) => {
      gl.useProgram(g.p)
      gl.uniform3fv(g.u("uEye"), eye); gl.uniform3fv(g.u("uRight"), right); gl.uniform3fv(g.u("uUp"), up); gl.uniform3fv(g.u("uFwd"), fwd)
      gl.uniform2f(g.u("uCentre"), cx, cy); gl.uniform2f(g.u("uSize"), w, h); gl.uniform1f(g.u("uFocal"), focal)
      gl.uniform1f(g.u("uLight"), light ? 1 : 0); gl.uniform2fv(g.u("uSlot"), pulse); gl.uniform3fv(g.u("uHue"), hues)
      gl.uniform3f(g.u("uPass"), passX, strength, way); gl.uniform3fv(g.u("uLearn"), colours.ok)
    }
    // light on dark adds up; on a light page it covers
    const glow = () => gl.blendFunc(gl.ONE, light ? gl.ONE_MINUS_SRC_ALPHA : gl.ONE)
    /** The half of the coil behind the blocks (1) or in front of them (-1). */
    const around = (face: number) => {
      if (shown < 0.01) return
      glow()
      for (const g of [coil, bead]) {
        use(g)
        gl.uniform1f(g.u("uWound"), wound); gl.uniform1f(g.u("uDone"), done); gl.uniform1f(g.u("uShow"), shown); gl.uniform1f(g.u("uSpin"), turn); gl.uniform1f(g.u("uFace"), face)
      }
      gl.useProgram(coil.p); gl.uniform1f(coil.u("uWidth"), light ? 2 : 2.4); gl.bindVertexArray(coilVao); gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, (COIL + 1) * 2, 2)
      gl.useProgram(bead.p); gl.uniform1f(bead.u("uDpr"), dpr); gl.bindVertexArray(beadVao); gl.drawArrays(gl.POINTS, 0, LAYERS * 2)
    }
    around(1)
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA)
    if (count) {
      use(block)
      const half = (SIDE / side / 2) * 0.64
      gl.uniform3f(block.u("uHalf"), THICK / 2, half, half); gl.uniform1f(block.u("uLive"), live * (1 - 0.35 * shown))
      gl.bindBuffer(gl.ARRAY_BUFFER, blockState); gl.bufferData(gl.ARRAY_BUFFER, state, gl.DYNAMIC_DRAW)
      gl.bindVertexArray(blockVao); gl.drawArraysInstanced(gl.TRIANGLES, 0, 36, count)
    }
    around(-1)
    glow()
    use(line)
    gl.uniform3fv(line.u("uColor"), colours["fg-3"]); gl.uniform1f(line.u("uAlpha"), light ? 0.3 : 0.4); gl.uniform1f(line.u("uSpin"), turn)
    gl.bindVertexArray(lineVao); gl.drawArrays(gl.LINES, 0, lineData.rings)
    gl.uniform3fv(line.u("uColor"), colours["fg-3"].map((c, n) => c + (colours.ok[n] - c) * shown)); gl.drawArrays(gl.LINES, lineData.rings, lineData.data.length / 4 - lineData.rings)
    use(wind)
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
  const loop = (now: number) => { raf = requestAnimationFrame(loop); if (!calmSince || now - calmSince < 800 || now - last > 30) draw(now) }
  if (!still) raf = requestAnimationFrame(loop)

  return {
    theme,
    update(d) {
      data = d
      if (d.tier.length !== count) {
        count = d.tier.length; const b = blocks(count); side = b.side
        state = new Float32Array(count * 4).fill(-1)
        gl.bindBuffer(gl.ARRAY_BUFFER, blockAt); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(b.at.reverse().flat()), gl.STATIC_DRAW)
      }
      if (still) draw(performance.now())
    },
    destroy() { cancelAnimationFrame(raf); off.abort(); gl.getExtension("WEBGL_lose_context")?.loseContext() },
  }
}
