/**
 * The engine drawn in 3D from its live readings (WebGL 2, no library). The sampled experts are glass blocks standing apart in
 * a matrix, one square a layer, first layer at the left: the colour is the place an expert lives in; the more it was used lately,
 * the brighter and denser its block. Each slot that reads or generates adds its colour to a wind that sweeps through the matrix from
 * left to right: broad and fast while it reads, fine while it writes. With nothing to do a light breeze is left.
 */
export interface Stream { mode: "off" | "read" | "write"; /** 0..1, how dense and how fast */ rate: number }
export interface SceneData { tier: readonly number[]; heat: readonly number[]; streams: readonly Stream[]; live: boolean }
/** The free area of the canvas to centre the picture in, in pixels. `calm`: behind a page that is read, at half the frames. */
export interface Layout { x: number; y: number; w: number; h: number; calm: boolean }
export interface Scene { update(d: SceneData): void; theme(): void; destroy(): void }

export const SLOTS = 8
const RIBBONS = 150, BENDS = 18, LAYERS = 16, LENGTH = 10.5, SIDE = 4.4, THICK = 0.36
type V3 = [number, number, number]

const COMMON = `#version 300 es
precision highp float;
uniform vec3 uEye, uRight, uUp, uFwd; uniform vec2 uCentre, uSize; uniform float uFocal;
vec3 view(vec3 p) { p -= uEye; return vec3(dot(p, uRight), dot(p, uUp), dot(p, uFwd)); }
vec2 screen(vec3 v) { return uCentre + uFocal * vec2(v.x, -v.y) / max(v.z, .5); }
vec4 clip(vec2 px, float z) { return vec4(px.x / uSize.x * 2. - 1., 1. - px.y / uSize.y * 2., 1.05 - 4.1 / z, 1.) * z; }   // near 2, far 80
const vec4 OUT = vec4(2., 2., 2., 1.);
const int N = ${SLOTS}; uniform vec4 uSlot[N]; uniform vec3 uHue[N];   // slot: phase, density, strength, 1 reads / 2 writes / 3 breeze
`
const BLOCK_VS = `${COMMON}
layout(location=0) in vec3 corner; layout(location=1) in vec3 normal; layout(location=2) in vec3 at; layout(location=3) in vec2 tierHeat;
uniform vec3 uHalf, uTier[4]; uniform float uLive;
out vec3 vl, vn, vw; flat out vec4 vc; flat out vec4 vg;
void main() {
  vec3 w = at + corner * uHalf, v = view(w); gl_Position = clip(screen(v), v.z); vl = corner; vn = normal; vw = w;
  float x = at.x / ${LENGTH.toFixed(1)} + .5, sum = 0.; vec3 tint = vec3(0.);
  for (int i = 0; i < N; i++) {
    if (uSlot[i].w < .5 || uSlot[i].w > 2.5) continue;
    float d = x - fract(uSlot[i].x * (uSlot[i].w < 1.5 ? 1.6 : 2.4) + float(i) * .27) * 1.6 + .3, g = exp(-d * d * 120.) * uSlot[i].z * .5;
    sum += g; tint += g * uHue[i];
  }
  vec3 c = uTier[int(tierHeat.x)]; c = mix(vec3(dot(c, vec3(.33))), c, .2 + .8 * uLive);
  vc = vec4(c, (.1 + .9 * pow(tierHeat.y, 1.2)) * (.2 + .8 * uLive)); vg = vec4(tint / max(sum, 1e-3), min(sum, .8));
}`
const BLOCK_FS = `#version 300 es
precision highp float; in vec3 vl, vn, vw; flat in vec4 vc; flat in vec4 vg; out vec4 o; uniform float uLight; uniform vec3 uEye;
void main() {
  vec3 n = normalize(vn), e = normalize(uEye - vw); if (dot(n, e) < 0.) discard;
  vec3 l = normalize(vec3(-.35, .85, .5));
  float lit = max(dot(n, l), 0.), rim = pow(1. - max(dot(n, e), 0.), 3.), spec = pow(max(dot(reflect(-l, n), e), 0.), 24.);
  vec3 q = abs(vl) * (1. - abs(n)); float m = max(q.x, max(q.y, q.z)), aa = fwidth(m), edge = smoothstep(.88 - aa, .91 + aa, m);
  vec3 hue = mix(vc.rgb, vg.rgb, vg.a); float glow = vc.a + vg.a * .7;
  vec3 dark = hue * (.16 + .32 * lit + .16 * rim) + spec * .12 + hue * glow * (.5 + .4 * lit) + edge * hue * (.4 + .7 * glow);
  vec3 pale = mix(vec3(.97), hue, .22 + .7 * min(glow, 1.)) * (.74 + .3 * lit) - edge * .1 * (1. - hue);
  float a = mix(.22 + .5 * min(glow, 1.), .3 + .55 * min(glow, 1.), uLight) + .3 * rim + .28 * edge;
  // premultiplied; on the dark page the glow comes on top of what the block covers
  o = vec4(mix(dark, pale, uLight) * a + hue * glow * .3 * (1. - uLight), a);
}`

const WIND_VS = `${COMMON}
layout(location=0) in vec2 q; layout(location=1) in vec4 seed;   // q: side, place along the ribbon; seed: slot, offset, angle, height
uniform vec3 uGust[6]; uniform float uWidth, uTime;
out vec2 vq; out vec4 vc;
vec3 path(float u, float slot, float turn, float lift) {
  float x = mix(-23., 23., u), near = exp(-x * x / 45.);
  // drawn together where it goes through the matrix, loose before and after
  float a = turn + slot * 1.3 + u * 2.6 + uTime * .04 + sin(u * 6. + uTime * .5 + turn) * .25;
  float r = mix(${(SIDE * 0.9).toFixed(2)}, ${(SIDE * 0.15).toFixed(2)}, near) + lift * mix(4.6, 4.2, near) + sin(u * 14. - uTime * 1.1 + turn * 3.) * .22;
  return vec3(x, sin(a) * r * .82 + sin(u * 5. + uTime * .3 + slot) * .5, cos(a) * r);
}
void main() {
  int i = int(seed.x); vec4 s = uSlot[i]; bool read = s.w < 1.5;
  float h = fract(seed.y * 61.7 + seed.z), g = fract(seed.y * 37.3 + seed.w * 5.1), head = fract(seed.y + s.x) * 1.15;
  float len = (read ? .2 : .14) * (.5 + g), u = clamp(head - len * (1. - q.y), 0., 1.);
  vec3 v = view(path(u, seed.x, seed.z, seed.w)), v2 = view(path(u + .006, seed.x, seed.z, seed.w)); vec2 p = screen(v), d = screen(v2) - p;
  d /= max(length(d), .001);
  float w = uWidth * (read ? 1.3 : .95) * (.4 + 1.3 * g * g) * clamp(uFocal / max(v.z, .5) / 34., .7, 2.4);
  gl_Position = s.w > .5 && h < s.y && v.z > 2. ? clip(p + vec2(-d.y, d.x) * q.x * w * 3., v.z) : OUT;
  // most of the wind has the slot's colour; some of it picks up the others
  vec3 c = mix(uHue[i], uGust[int(g * 5.99)], fract(h * 7.) > .5 ? .75 : .1);
  vq = q; vc = vec4(c, smoothstep(0., .07, u) * (1. - smoothstep(.85, 1., u)) * s.z * (.5 + .5 * g));
}`
const WIND_FS = `#version 300 es
precision highp float; in vec2 vq; in vec4 vc; out vec4 o; uniform float uLight;
void main() {
  float x = abs(vq.x), t = vq.y, taper = pow(t, 1.5) * (1. - smoothstep(.75, 1., t));
  float core = exp(-x * x * 40.), glow = exp(-x * x * 6.) * .4 * (1. - uLight * .5), a = (core + glow) * taper * vc.a;
  o = vec4(mix(vc.rgb, vec3(1.), core * .4 * (1. - uLight)) * a, a * uLight);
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

/** The floor grid, and a slowly turning ring at each end. */
function lines(): Float32Array {
  const v: number[] = [], floor = -SIDE / 2 - 1.1
  const seg = (a: V3, b: V3, s: number) => v.push(...a, s, ...b, s)
  // long lines are cut in pieces, because their fading is worked out at the ends
  for (let i = -20; i <= 20; i += 2) for (let j = -20; j < 20; j += 2) { seg([i, floor, j], [i, floor, j + 2], 0.5); seg([j, floor, i], [j + 2, floor, i], 0.5) }
  for (const x of [-LENGTH / 2 - 1.1, LENGTH / 2 + 1.1]) {
    const r = SIDE * 0.78, at = (a: number, q: number): V3 => [x, Math.cos(a) * q, Math.sin(a) * q], step = Math.PI / 48
    for (let i = 0; i < 96; i++) {
      if (i % 32 < 26) seg(at(i * step, r), at((i + 1) * step, r), -1)
      if (i % 4 === 0) seg(at(i * step, r + 0.14), at(i * step, r + (i % 16 ? 0.26 : 0.42)), -0.8)
      seg(at(i * step, r - 0.2), at((i + 1) * step, r - 0.2), 0.35)
    }
  }
  return new Float32Array(v)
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
  const block = program(BLOCK_VS, BLOCK_FS), wind = program(WIND_VS, WIND_FS), line = program(LINE_VS, LINE_FS)
  const buffer = (data?: Float32Array) => { const b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b); if (data) gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW); return b }
  const attr = (b: WebGLBuffer | null, loc: number, size: number, each: number, stride = 0, offset = 0) => { gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, size, gl.FLOAT, false, stride, offset); gl.vertexAttribDivisor(loc, each) }
  const vao = (fill: () => void) => { const v = gl.createVertexArray(); gl.bindVertexArray(v); fill(); return v }

  // glass has to be drawn from far to near; seen from the left and above that is the last expert first
  const box = buffer(cube()), blockAt = buffer(), blockState = buffer()
  const blockVao = vao(() => { attr(box, 0, 3, 0, 24); attr(box, 1, 3, 0, 24, 12); attr(blockAt, 2, 3, 1); attr(blockState, 3, 2, 1) })

  let rnd = 7
  const random = () => (rnd = (rnd * 16807) % 2147483647) / 2147483647
  const seeds = new Float32Array(SLOTS * RIBBONS * 4)
  for (let i = 0; i < SLOTS * RIBBONS; i++) seeds.set([Math.floor(i / RIBBONS), ((i % RIBBONS) + random()) / RIBBONS, random() * 6.283, random()], i * 4)
  const ribbon = new Float32Array(Array.from({ length: BENDS + 1 }, (_, i) => [-1, i / BENDS, 1, i / BENDS]).flat())
  const windVao = vao(() => { attr(buffer(ribbon), 0, 2, 0); attr(buffer(seeds), 1, 4, 1) })
  const lineData = lines(), lineVao = vao(() => attr(buffer(lineData), 0, 4, 0))

  let data: SceneData = { tier: [], heat: [], streams: [], live: false }, count = 0, state = new Float32Array(0), side = 1
  let colours: Record<string, V3> = {}, light = false, hues: number[] = []
  const slot = new Float32Array(SLOTS * 4)
  let live = 0, turn = 0, raf = 0, last = 0, time = 40, calm = false
  let yaw = 0, pitch = 0, toYaw = 0, toPitch = 0

  const theme = () => {
    const c = document.createElement("canvas").getContext("2d", { willReadFrequently: true })!, css = getComputedStyle(canvas)
    c.canvas.width = c.canvas.height = 1
    colours = Object.fromEntries(["s0", "s1", "s2", "s3", "gpu0", "gpu1", "ram", "err", "fg-3", "bg"].map((n) => {
      c.fillStyle = css.getPropertyValue(`--${n}`); c.fillRect(0, 0, 1, 1)
      const [r, g, b] = c.getImageData(0, 0, 1, 1).data
      return [n, [r / 255, g / 255, b / 255] as V3]
    }))
    hues = Array.from({ length: SLOTS }, (_, i) => colours[`s${i % 4}`]).flat()
    light = css.colorScheme.includes("light")
    if (still) draw(performance.now())
  }

  function draw(now: number) {
    const dt = Math.min(0.1, (now - last) / 1000 || 0); last = now
    const place = layout(), w = canvas.clientWidth, h = canvas.clientHeight, dpr = Math.min(place.calm ? 1 : 1.75, devicePixelRatio || 1)
    if (!w || !h || !gl) return
    calm = place.calm; time += dt
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) { canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr) }
    const ease = still ? 1 : 1 - Math.exp(-dt * 3.5)
    live += ((data.live ? 1 : 0) - live) * ease
    yaw += (toYaw - yaw) * ease; pitch += (toPitch - pitch) * ease
    turn += dt * (0.12 + 0.5 * Math.max(0, ...data.streams.map((s) => (s.mode === "off" ? 0 : s.rate))))

    // the camera sways around the slabs; their size follows the free area
    const y = -0.62 + yaw + (still ? 0 : Math.sin(now / 9000) * 0.1), p = 0.36 + pitch + (still ? 0 : Math.sin(now / 13000) * 0.03), D = 20
    const eye: V3 = [Math.sin(y) * Math.cos(p) * D, Math.sin(p) * D, Math.cos(y) * Math.cos(p) * D]
    const fwd: V3 = [-eye[0] / D, -eye[1] / D, -eye[2] / D], right: V3 = [Math.cos(y), 0, -Math.sin(y)]
    const up: V3 = [right[1] * fwd[2] - right[2] * fwd[1], right[2] * fwd[0] - right[0] * fwd[2], right[0] * fwd[1] - right[1] * fwd[0]]
    const focal = D * Math.min(place.w / 13.5, place.h / 9.2)

    const resting = data.live && data.streams.every((s) => s.mode === "off")
    for (let i = 0; i < SLOTS; i++) {
      const s = data.streams[i], on = s && s.mode !== "off", breeze = resting && !!s, k = i * 4
      slot[k + 2] += ((on ? 1 : breeze ? 0.55 : 0) - slot[k + 2]) * ease
      if (breeze) { slot[k + 3] = 3; slot[k + 1] = 0.3 } else if (on) { slot[k + 3] = s.mode === "read" ? 1 : 2; slot[k + 1] = 0.5 + 0.5 * s.rate } else if (slot[k + 2] < 0.02) slot[k + 3] = 0
      slot[k] = (slot[k] + dt * (slot[k + 3] === 1 ? 0.12 + 0.12 * (s?.rate ?? 0) : 0.06 + 0.08 * (s?.rate ?? 0))) % 100
    }
    for (let i = 0; i < count; i++) { const k = (count - 1 - i) * 2; state[k] = data.tier[i] ?? 0; state[k + 1] += ((data.heat[i] ?? 0) - state[k + 1]) * ease }

    gl.viewport(0, 0, canvas.width, canvas.height); gl.clearColor(...colours.bg, 1)
    gl.clear(gl.COLOR_BUFFER_BIT); gl.disable(gl.DEPTH_TEST); gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA)
    const use = (g: typeof block) => {
      gl.useProgram(g.p)
      gl.uniform3fv(g.u("uEye"), eye); gl.uniform3fv(g.u("uRight"), right); gl.uniform3fv(g.u("uUp"), up); gl.uniform3fv(g.u("uFwd"), fwd)
      gl.uniform2f(g.u("uCentre"), place.x + place.w / 2, place.y + place.h / 2); gl.uniform2f(g.u("uSize"), w, h); gl.uniform1f(g.u("uFocal"), focal)
      gl.uniform1f(g.u("uLight"), light ? 1 : 0); gl.uniform4fv(g.u("uSlot"), slot); gl.uniform3fv(g.u("uHue"), hues)
    }
    if (count) {
      use(block)
      const half = (SIDE / side / 2) * 0.64
      gl.uniform3f(block.u("uHalf"), THICK / 2, half, half); gl.uniform1f(block.u("uLive"), live)
      gl.uniform3fv(block.u("uTier"), [colours.gpu0, colours.gpu1, colours.ram, colours.err].flat())
      gl.bindBuffer(gl.ARRAY_BUFFER, blockState); gl.bufferData(gl.ARRAY_BUFFER, state, gl.DYNAMIC_DRAW)
      gl.bindVertexArray(blockVao); gl.drawArraysInstanced(gl.TRIANGLES, 0, 36, count)
    }
    // light on dark adds up; on a light page it covers
    gl.blendFunc(gl.ONE, light ? gl.ONE_MINUS_SRC_ALPHA : gl.ONE)
    use(line)
    gl.uniform3fv(line.u("uColor"), colours["fg-3"]); gl.uniform1f(line.u("uAlpha"), light ? 0.3 : 0.4); gl.uniform1f(line.u("uSpin"), turn)
    gl.bindVertexArray(lineVao); gl.drawArrays(gl.LINES, 0, lineData.length / 4)
    use(wind)
    gl.uniform1f(wind.u("uWidth"), light ? 1.8 : 2.2); gl.uniform1f(wind.u("uTime"), time)
    gl.uniform3fv(wind.u("uGust"), ["s0", "s1", "s2", "s3", "gpu0", "gpu1"].flatMap((n) => colours[n]))
    gl.bindVertexArray(windVao); gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, (BENDS + 1) * 2, SLOTS * RIBBONS)
  }

  // turn it by dragging the free area; it swings back when let go
  let from: { x: number; y: number } | null = null
  const down = (e: PointerEvent) => { if (e.pointerType === "touch" || !(e.target as Element).closest?.("[data-stage]")) return; e.preventDefault(); from = { x: e.clientX, y: e.clientY } }
  const move = (e: PointerEvent) => { if (from) { toYaw = (from.x - e.clientX) / 220; toPitch = Math.max(-0.3, Math.min(0.9, (e.clientY - from.y) / 260)) } }
  const release = () => { from = null; toYaw = toPitch = 0 }
  const off = new AbortController()
  if (!still) for (const [name, fn] of [["pointerdown", down], ["pointermove", move], ["pointerup", release], ["pointercancel", release]] as const) window.addEventListener(name, fn, { signal: off.signal })

  theme()
  const loop = (now: number) => { raf = requestAnimationFrame(loop); if (!calm || now - last > 30) draw(now) }
  if (!still) raf = requestAnimationFrame(loop)

  return {
    theme,
    update(d) {
      data = d
      if (d.tier.length !== count) {
        count = d.tier.length; const b = blocks(count); side = b.side
        state = new Float32Array(count * 2)
        gl.bindBuffer(gl.ARRAY_BUFFER, blockAt); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(b.at.reverse().flat()), gl.STATIC_DRAW)
      }
      if (still) draw(performance.now())
    },
    destroy() { cancelAnimationFrame(raf); off.abort(); gl.getExtension("WEBGL_lose_context")?.loseContext() },
  }
}
