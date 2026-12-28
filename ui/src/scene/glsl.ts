/** The shaders of the 3D picture (scene.ts). Colours leave them premultiplied: on the dark page light adds up, on the light one it covers. */
import { SHEETS } from "./sheets"
import { SHELL } from "./shell"
import { BOWL, LATE, LAYERS, LENGTH, SIDE } from "./training"

export const SLOTS = 8
const f = (v: number, digits = 3) => v.toFixed(digits)
const HEAD = `#version 300 es
precision highp float;
`

const COMMON = `${HEAD}
uniform vec3 uEye, uRight, uUp, uFwd; uniform vec2 uCentre, uSize; uniform float uFocal;
vec3 view(vec3 p) { p -= uEye; return vec3(dot(p, uRight), dot(p, uUp), dot(p, uFwd)); }
vec2 screen(vec3 v) { return uCentre + uFocal * vec2(v.x, -v.y) / max(v.z, .5); }
vec4 clip(vec2 px, float z) { return vec4(px.x / uSize.x * 2. - 1., 1. - px.y / uSize.y * 2., 1.05 - 4.1 / z, 1.) * z; }   // near 2, far 80
const vec4 OUT = vec4(2., 2., 2., 1.);
const int N = ${SLOTS}; uniform vec2 uSlot[N]; uniform vec3 uHue[N];   // slot: phase and strength of its pulse through the blocks
uniform vec3 uPass, uLearn;   // training: where its light is, how strong, which way it runs; its colour
uniform vec3 uBand;   // the light runs along the pipe (z = 0) or up between these heights (z = 1)
float pass(vec3 p) {
  float q = uBand.z < .5 ? p.x : ((p.y - uBand.x) / (uBand.y - uBand.x) - .5) * ${f(LENGTH)};
  float d = (q - uPass.x) * uPass.z; return exp(-d * d * (d > 0. ? 7. : uBand.z < .5 ? .9 : .35)) * uPass.y;
}
float tip(float t, float at, float k) { float d = (t - at) * k; return exp(-d * d); }
`
/** A soft bump around 0, nothing beyond 1: cheaper for a pixel than an exponential. */
const BUMP = `float bump(float x) { x = max(0., 1. - x * x); return x * x; }
`

/** The blocks. `moods` adds what they show while the engine sleeps, loads, wakes or has just come up; at work they are drawn without it, which costs less. */
const withMoods = (shader: string, moods: boolean) => (moods ? shader.replace(HEAD, `${HEAD}#define MOODS
`) : shader)
export const blockVs = (moods: boolean): string => withMoods(BLOCK_VS, moods), blockFs = (moods: boolean): string => withMoods(BLOCK_FS, moods)

const BLOCK_VS = `${COMMON}
layout(location=0) in vec3 corner; layout(location=1) in vec3 normal; layout(location=2) in vec3 at; layout(location=3) in vec4 look;   // colour, heat
layout(location=4) in vec3 up;   // of a plate: where it looks
layout(location=5) in float own;   // of a block: its turn among those a slot keeps
uniform vec3 uKeep[N];   // slot: the share of the blocks it may pick, before and behind the light that chooses, and where that light is
uniform vec3 uHalf; uniform float uLive;
uniform float uBowl;   // 1: the plates of the n-gram table
out vec3 vl, vn, vw; flat out vec3 vk; flat out vec4 vc; flat out vec4 vg;
#ifdef MOODS
uniform vec3 uSweep; uniform float uDim, uBreath, uFull; flat out vec3 vs;   // vs: how far it sleeps, how solid it is, the light that goes along
#endif
void main() {
  // the wave of each slot at work: a steep front and a longer tail, layer after layer; what it reaches swells and takes its colour
  float x = at.x / ${f(LENGTH)} + .5, sum = 0., top = 0., work = 0., held = 0.; vec3 tint = vec3(0.);
  for (int i = 0; i < N; i++) {
    if (uSlot[i].y < .004) continue;
    float d = x - fract(uSlot[i].x + float(i) * .27) * 1.8 + .4, g = exp(-d * d * (d > 0. ? 420. : 90.)) * uSlot[i].y;
    if (min(uKeep[i].x, uKeep[i].y) < .999) {
      // a slot that may not pick this block passes it by; the light that chooses goes from layer to layer and shines on what stays
      float turn = fract(own + float(i) * .618), was = step(turn, uKeep[i].x), is = step(turn, uKeep[i].y), late = (uKeep[i].z - x) * 9.;
      float on = mix(was, is, clamp(late, 0., 1.)), front = exp(-late * late) * step(uKeep[i].z, 1.12) * uSlot[i].y;
      g = g * on + front * (.35 + .65 * is); held = max(held, on * uSlot[i].y);
    } else held = max(held, uSlot[i].y);
    work = max(work, uSlot[i].y);
    sum += g; top = max(top, g); tint += g * uHue[i];
  }
  vec3 home = at;
  float dim = 0.;
#ifdef MOODS
  // sleep goes through the layers from the last to the first, waking from the first to the last
  dim = smoothstep(0., 1., clamp(uDim * 2.2 - 1.2 * (1. - x), 0., 1.)) * uBreath;
  // a block that is not there yet is an empty frame; its turn comes with the front: it comes down from above into its frame
  float far = x + .05 * fract(at.y * 3.7 + at.z * 5.3) - uFull * 1.09, comes = clamp(far / .16, 0., 1.), solid = uFull > .995 ? 1. : (1. - smoothstep(0., .85, comes)) * step(.004, uFull);
  if (uFull > .004 && uFull <= .995 && far > 0.) home.y += comes * comes * 2.6 * (1. - smoothstep(.16, .2, far));
  float along = exp(-abs(uSweep.x - x) * uSweep.z) * uSweep.y; top = max(top, along * .8);
  vs = vec3(dim, solid, along);
#endif
  float t = pass(home); sum += t; top = max(top, t); tint += t * uLearn;
  // what no slot at work may pick draws back
  float stay = work > .004 ? mix(1., held / work, min(1., work * 2.)) : 1.;
  vec3 off = corner * uHalf * (1. + .38 * top) * (.62 + .38 * stay), n = normal;
  if (uBowl > .5) {
    // turned about the upright line too, so that its sides follow its ring
    vec3 k = normalize(vec3(-at.z * 1.85, 1e-4, at.x)); k = normalize(k - up * dot(k, up)); mat3 m = mat3(k, up, cross(k, up)); off = m * off; n = m * n;
  }
  vec3 w = home + off, v = view(w);
  if (dot(n, uEye - w) < 0.) { gl_Position = OUT; return; }   // a face that looks away is not drawn at all
  gl_Position = clip(screen(v), v.z); vl = corner; vn = n; vk = normal; vw = w;
  vec3 c = look.rgb; c = mix(vec3(dot(c, vec3(.33))), c, (.2 + .8 * uLive) * (1. - .6 * dim));
  float heat = (.1 + .9 * pow(look.a, 1.2)) * (.2 + .8 * uLive) * (1. - .85 * dim) * (.12 + .88 * stay);
  vc = vec4(c, heat); vg = vec4(tint / max(sum, 1e-3), top);
}`
const BLOCK_FS = `${HEAD}in vec3 vl, vn, vw; flat in vec3 vk; flat in vec4 vc; flat in vec4 vg; out vec4 o; uniform float uLight, uGlow; uniform vec3 uEye;
#ifdef MOODS
flat in vec3 vs; uniform vec3 uFront;
#endif
void main() {
  vec3 n = normalize(vn), e = normalize(uEye - vw);
  if (uGlow > 0.) { o = vec4(vg.rgb, uLight) * vg.a * vg.a * .09; return; }   // for the haze: only what the light touches
  vec3 l = normalize(vec3(-.35, .85, .5));
  float lit = max(dot(n, l), 0.), rim = 1. - max(dot(n, e), 0.), spec = max(dot(reflect(-l, n), e), 0.);
  rim *= rim * rim; spec *= spec * spec; spec *= spec; spec *= spec; spec *= spec;   // to the third and the 24th: products cost a pixel less than pow
  vec3 q = abs(vl) * (1. - abs(vk)); float m = max(q.x, max(q.y, q.z)), aa = fwidth(m), edge = smoothstep(.88 - aa, .91 + aa, m);
  vec3 hue = mix(vc.rgb, vg.rgb, min(1., vg.a * 1.1)); float glow = mix(vc.a, .85, vg.a);
  bool day = uLight > .5; vec3 c; float a = .3 * rim + .28 * edge;   // only the colour of the page's own theme is worked out
  if (day) { c = mix(mix(vec3(.97), hue, .36 + .6 * min(glow, 1.)) * (.74 + .3 * lit), hue * .8, edge * .45); a += .4 + .5 * min(glow, 1.); }
  else { c = hue * (.16 + .32 * lit + .16 * rim) + spec * .12 + hue * glow * (.5 + .4 * lit) + edge * hue * (.4 + .7 * glow); a += .22 + .5 * min(glow, 1.); }
#ifdef MOODS
  float quiet = 1. - .35 * vs.x * (1. - vg.a); c = day ? mix(vec3(1.), c, quiet) : c * quiet + hue * edge * .3 * vs.x * (1. - vg.a);
  a = mix(.05 + .22 * edge, a, vs.y); glow *= vs.y;
  float front = min(1., vs.z) * (.25 + .75 * vs.y);   // the light that goes along as it loads, wakes or is ready
  c = day ? mix(c, uFront, .7 * front) : mix(c, uFront * (.8 + edge), .75 * front); a = max(a, .6 * front);
#endif
  // on the dark page the glow comes on top of what the block covers
  o = vec4(c * a + (day ? vec3(0.) : hue * glow * .3), a);
}`

export const WIND_VS = `${COMMON}
layout(location=0) in vec2 q; layout(location=1) in vec4 seed; layout(location=2) in vec3 fly;
// q: side, place along the strand; seed: slot, lane in the pipe, chance; fly: how far its head is, its length, its breadth
uniform vec3 uGust[6]; uniform float uWidth, uTime;
uniform vec3 uAir[N];   // slot: the share of the experts it may pick, how much the number a word uses moves, how many adapters it has
uniform vec3 uThread[${SLOTS * 3}];   // slot: the colours of its first three adapters
out vec2 vq; out vec4 vc; out float vp; flat out float vm; flat out vec3 t1, t2, t3;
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
  // a word that uses more experts is a swelling in the strand
  float bead = .5 + .5 * sin(w.x * 1.3 - uTime * 2.6 + seed.w * 40.); bead *= bead * bead;
  float wide = uWidth * fly.z * clamp(uFocal / max(v.z, .5) / 34., .7, 2.4) * (1. + uAir[i].y * (2.6 * bead - .45)) * (1. + .9 * min(1., uAir[i].z));
  gl_Position = fly.y > 0. && v.z > 2. ? clip(p + vec2(-d.y, d.x) * q.x * wide * 3., v.z) : OUT;
  // most strands have the slot's colour; some pick up the others
  vec3 c = mix(uHue[i], uGust[int(seed.w * 5.99)], fract(seed.w * 13.) > .6 ? .7 : .08);
  // adapters: the strand is a braid, a thread in the slot's colour and one more for each of them
  vm = uAir[i].z; vp = w.x * 1.5 - uTime * 1.1 + seed.w * 30.; t1 = uThread[i * 3]; t2 = uThread[i * 3 + 1]; t3 = uThread[i * 3 + 2];
  c = mix(c, uHue[i], min(1., vm));
  // what the slot may not pick is stopped at the mouth, and flares there
  float cut = smoothstep(uAir[i].x - .02, uAir[i].x + .02, fract(seed.w * 5.37)), gate = w.x + 6.2;
  float air = (1. - cut * smoothstep(-.4, .5, gate)) * (1. + cut * 2. * exp(-gate * gate * 5.)) * (1. + .5 * uAir[i].y * bead);
  vq = q; vc = vec4(c, air * smoothstep(0., .1, u) * (1. - smoothstep(.85, 1., u)) * (.45 + .55 * fract(seed.w * 3.3)) * mix(1., .7, pipe(w.x)));
}`
export const WIND_FS = `${HEAD} in vec2 vq; in vec4 vc; in float vp; flat in float vm; flat in vec3 t1, t2, t3; out vec4 o; uniform float uLight;
void main() {
  if (vm > .02) {
    // threads that wind around each other: the one in front is the brighter
    vec3 sum = vec3(0.); float all = 0., ends = smoothstep(0., .5, vq.y) * (1. - smoothstep(.8, 1., vq.y)), side = 1. - vq.x * vq.x;
    for (int k = 0; k < 4; k++) {
      float there = k == 0 ? 1. : clamp(vm - float(k) + 1., 0., 1.); if (there < .01) break;
      float turn = vp + 6.2832 * float(k) / (vm + 1.), d = vq.x - sin(turn) * .52, thread = (exp(-d * d * 110.) + exp(-d * d * 14.) * .2 * (1. - uLight * .5)) * (.7 + .3 * cos(turn)) * there;
      sum += (k == 0 ? vc.rgb : k == 1 ? t1 : k == 2 ? t2 : t3) * thread; all += thread;
    }
    float a = min(all, 1.) * ends * side * vc.a * 1.25; o = vec4(sum / max(all, .001) * a, a * uLight); return;
  }
  float x = abs(vq.x), t = vq.y, taper = smoothstep(0., .6, t) * (1. - smoothstep(.75, 1., t));
  float core = exp(-x * x * 40.), glow = exp(-x * x * 6.) * .4 * (1. - uLight * .5), a = (core + glow) * taper * vc.a;
  o = vec4(mix(vc.rgb, vec3(1.), core * .25 * (1. - uLight)) * a, a * uLight);
}`

export const LINE_VS = `${COMMON}
layout(location=0) in vec4 p; uniform float uSpin; out float va;   // xyz, strength (negative: turns with uSpin)
void main() {
  vec3 w = p.xyz; if (p.w < 0.) { float c = cos(uSpin), s = sin(uSpin); if (w.x > 0.) s = -s; w.yz = mat2(c, s, -s, c) * w.yz; }
  vec3 v = view(w); gl_Position = v.z > .5 ? clip(screen(v), v.z) : OUT;
  va = abs(p.w) * clamp(1.7 - length(w.xz) / 15., 0., 1.);
}`
export const LINE_FS = `${HEAD} in float va; out vec4 o; uniform vec3 uColor; uniform float uAlpha, uLight;
void main() { o = vec4(uColor, uLight) * va * uAlpha; }`

/** A lookup in the n-gram table: a beam from its plate straight into a block. It is there at once and goes out. */
export const BOLT_VS = `${COMMON}
layout(location=0) in vec2 q; layout(location=1) in vec4 from; layout(location=2) in vec3 to; layout(location=3) in vec3 hue;   // from: the plate, and how old it is, 0..1
uniform float uWidth; out float vx, vu, va; out vec3 vc;
void main() {
  float shot = min(1., from.w * 9.), u = q.y * shot; vec3 a = from.xyz, v = view(mix(a, to, u)); vec2 p = screen(v), d = screen(view(to)) - screen(view(a)); d /= max(length(d), .001);
  float left = 1. - from.w, wide = uWidth * clamp(uFocal / max(v.z, .5) / 34., .7, 2.4) * (.55 + .45 * left);
  vx = q.x; vu = u; va = left * left; vc = hue; gl_Position = from.w > 0. && from.w < 1. ? clip(p + vec2(-d.y, d.x) * q.x * wide * 4., v.z) : OUT;
}`
export const BOLT_FS = `${HEAD} in float vx, vu, va; in vec3 vc; out vec4 o; uniform float uLight;
void main() {
  // a white core as thin as a hair in a sleeve of light, wider where it strikes and where it leaves
  float x = vx * vx, ends = exp(-(1. - vu) * 22.) + .5 * exp(-vu * 30.), core = exp(-x * mix(90., 22., min(1., ends))), a = (core + exp(-x * 7.) * (.38 + .5 * ends)) * va;
  o = vec4(mix(vc, vec3(1.), core * .75 * (1. - uLight)) * a, a * uLight);
}`

/* ---- the 2-bit copies: the tiles of the shell around the blocks, and the waves between them ---- */

export const SHELL_VS = `${COMMON}
layout(location=0) in vec3 at; layout(location=1) in vec4 ink; out vec4 vc; void main() { vec3 v = view(at); vc = ink; gl_Position = clip(screen(v), v.z); }`
export const SHELL_FS = `${HEAD} in vec4 vc; out vec4 o; void main() { o = vc; }`

/** The front of a wave: it leaves as an arc of the shell and flattens to the side of the blocks it reaches. Twice each: a curtain as wide as the layer, and the light it trails in the plane of the layer. */
export const FRONT_VS = `${COMMON}
layout(location=0) in vec2 q; layout(location=1) in vec4 wave;   // side, place along the arc; along the pipe, angle, how far it is (1: at the blocks), strength
uniform float uShow, uCurtain; out vec2 vq; out float va;
void main() {
  float t = wave.z, u = q.y * 2. - 1., a = wave.y + u * (.22 + .4 * min(t, 1.)), c = cos(a), s = sin(a), wall = ${f(SIDE / 2 + 0.05)} / max(abs(c), abs(s));
  float way = clamp(t * (1. - .25 * u * u), 0., 1.), at = mix(${f(SHELL.round)}, wall, way * way * (3. - 2. * way)), r = uCurtain > .5 || q.x > 0. ? at : min(${f(SHELL.round)}, at + .2 + 1.3 * min(1., t));
  vec3 v = view(vec3(wave.x + uCurtain * q.x * .42, c * r, s * r)); gl_Position = clip(screen(v), v.z);
  vq = vec2(q.x, u); va = wave.w * uShow * smoothstep(0., .25, t) * (1. - smoothstep(.95, 1.4, t));
}`
export const FRONT_FS = `${HEAD} in vec2 vq; in float va; out vec4 o; uniform float uLight, uCurtain; uniform vec3 uRam;
void main() {
  float ends = 1. - vq.y * vq.y, x = vq.x * vq.x, tail = vq.x * .5 + .5, crest = uCurtain * exp(-x * 9.) * (1. - x), a = min(1., (uCurtain > .5 ? crest * .95 + .3 * (1. - x) : tail * tail * .6) * ends * va);
  o = vec4(mix(uRam, vec3(1.), crest * .35 * (1. - uLight)) * a, a * uLight);
}`

/* ---- search vectors: sheets of text that pass the first layers, and the ring of points they become (sheets.ts) ---- */

export const SHEET_VS = `${COMMON}
layout(location=0) in vec2 q; layout(location=1) in vec4 sheet;   // corner; age in seconds, place in the group, a chance of its own, angle in the ring
uniform float uEnd, uShow, uTurn; out vec2 vq; out vec4 ve; flat out float vo;   // ve: how much it is a point, how far it is read, light of a layer, how visible
vec3 way(vec3 a, vec3 va, vec3 b, vec3 vb, float t) { float s = t * t, c = s * t; return a * (2. * c - 3. * s + 1.) + va * (c - 2. * s + t) + b * (3. * s - 2. * c) + vb * (c - s); }
void main() {
  float t = sheet.x, k = sheet.y, own = sheet.z, inside = (uEnd - ${f(SHEETS.mouth)}) / ${f(SHEETS.speed)}, sway = own * 6.283 + t * 1.1;
  // two rows of four, one a little behind the other, so that they enter like pages that are turned
  vec3 lane = vec3(-.16 * mod(k, 4.), (k < 3.5 ? 1. : -1.) * .98, (mod(k, 4.) - 1.5) * 1.12), mouth = vec3(${f(SHEETS.mouth)}, 0., 0.) + lane, last = vec3(uEnd, 0., 0.) + lane * vec3(.3, 1., 1.);
  float come = clamp(t / ${f(SHEETS.come)}, 0., 1.), pass = clamp((t - ${f(SHEETS.come)}) / inside, 0., 1.), leave = clamp((t - ${f(SHEETS.come)} - inside) / ${f(SHEETS.leave)}, 0., 1.);
  vec3 from = vec3(-9.2, 4.2, -4.6) + vec3(-1.4 * fract(own * 7.1), 1.1 * (fract(own * 3.7) - .5), 3.4 * (fract(own * 5.3) - .5));
  float a = sheet.w + uTurn, r = (fract(own * 9.7) - .5) * ${f(SHEETS.band)};
  vec3 seat = vec3(cos(a) * (${f(BOWL.x + SHEETS.out)} + r), ${f(SHEETS.y)}, sin(a) * (${f(BOWL.z + SHEETS.out)} + r)), w = come < 1. ? way(from, vec3(12., 6., 2.), mouth, vec3(${f(SHEETS.speed * SHEETS.come)}, 0., 0.), come) : leave <= 0. ? mix(mouth, last, pass)
    : way(last, vec3(${f(SHEETS.speed * SHEETS.leave * 0.8)}, 0., 0.), seat, vec3(-sin(a) * 4., -1.5, cos(a) * 3.), leave);
  w.y += sin(sway) * .1 * (1. - come);
  // it looks at the reader first and turns into the way of the pipe
  float turn = smoothstep(.35, .95, come), point = smoothstep(0., .22, leave);
  vec3 x = normalize(mix(uRight + uFwd * .5 * sin(sway), vec3(0., 0., 1.), turn)), y = normalize(mix(uUp + uRight * .16 * cos(sway), vec3(0., 1., 0.), turn));
  x = normalize(mix(x, uRight, point)); y = normalize(mix(y, uUp, point));
  w += (x * q.x * mix(.36, .11, point) + y * q.y * mix(.46, .11, point)) * (1. - .1 * pass);
  float near = fract((w.x + ${f(LENGTH / 2)}) / ${f(LENGTH / (LAYERS - 1))} + .5) - .5;
  vq = q; vo = own; ve = vec4(point, pass, pass > 0. && leave <= 0. ? exp(-near * near * 22.) : 0., uShow * smoothstep(0., .22, come) * (1. - smoothstep(.93, 1., leave)));
  vec3 v = view(w); gl_Position = v.z > 2. ? clip(screen(v), v.z) : OUT;
}`
export const SHEET_FS = `${HEAD} in vec2 vq; in vec4 ve; flat in float vo; out vec4 o; uniform float uLight; uniform vec3 uPaper;
void main() {
  float d = dot(vq, vq), dot_ = exp(-d * 26.) + .35 * exp(-d * 5.) * (1. - d);
  if (ve.x >= 1.) { float a = max(0., dot_) * ve.w; o = vec4(uPaper * a, a * uLight); return; }
  // lines of text as long as chance has it; while the sheet is read they fall apart into points
  vec2 p = vec2(vq.x * .5 + .5, .5 - vq.y * .5); float row = floor(p.y * 9.), at = fract(p.y * 9.), size = row < .5 || row > 7.5 ? 0. : row < 1.5 ? .5 : .55 + .3 * fract(sin(row * 12.7 + vo * 91.) * 437.5);
  float aa = fwidth(p.y) * 9., line = smoothstep(.3 - aa, .3 + aa, at) * (1. - smoothstep(.62 - aa, .62 + aa, at)) * step(.12, p.x) * step(p.x, .12 + size);
  float bead = smoothstep(.5, .1, abs(fract(p.x * 11.) - .5)); line *= mix(1., bead, smoothstep(.1, .8, ve.y));
  vec2 e = abs(vq); float edge = max(smoothstep(1. - fwidth(e.x) * 2., 1., e.x), smoothstep(1. - fwidth(e.y) * 2., 1., e.y));
  float a, ink = line * (.62 + .5 * ve.z) * (1. - .35 * ve.y); vec3 c;
  if (uLight > .5) { a = min(1., .62 + .38 * edge); c = mix(vec3(1.), uPaper, min(1., ink * .85 + edge * .55)); }
  else { a = .5 - .2 * smoothstep(0., .1, ve.y); c = uPaper * (.11 + .1 * ve.z + ink * .95 + edge * (.38 + .5 * ve.z)); }
  float whole = (1. - ve.x) * ve.w, spot = max(0., dot_) * ve.x * ve.w;
  o = vec4(c * (uLight > .5 ? a : 1.) * whole + uPaper * spot, a * whole + spot * uLight);
}`

/** The ring. A place without its vector yet is dust. */
export const RING_VS = `${COMMON}
layout(location=0) in vec2 q; layout(location=1) in vec4 spot;   // corner; angle, how far out, a chance of its own, its turn
uniform float uShow, uTurn, uFill, uFace, uTime; out vec2 vq; out float va; flat out float vo;
void main() {
  float a = spot.x + uTurn, own = spot.z, there = smoothstep(-.0015, .0015, uFill - spot.w), fresh = there * exp(-(uFill - spot.w) * 60.);
  vec3 ring = vec3(cos(a) * (${f(BOWL.x + SHEETS.out)} + spot.y), 0., sin(a) * (${f(BOWL.z + SHEETS.out)} + spot.y)), v = view(ring + vec3(0., ${f(SHEETS.y)} + (fract(own * 17.3) - .5) * .2, 0.));
  float glint = .72 + .28 * sin(uTime * (.5 + own) + own * 40.), size = max(1.1, clamp(uFocal / max(v.z, .5) * .05, 1., 3.4) * (.55 + .75 * fract(own * 5.7)) * (there > .5 ? 1. + .5 * fresh : .6)) * 2.2;
  vq = q; vo = own; va = uShow * mix(.13, .5 * glint + .5 * fresh + .16, there);
  gl_Position = dot(ring, uFwd) * uFace > 0. && v.z > 2. ? clip(screen(v) + q * size, v.z) : OUT;
}`
export const RING_FS = `${HEAD} in vec2 vq; in float va; flat in float vo; out vec4 o; uniform float uLight; uniform vec3 uPaper, uCard0, uCard1;
void main() {
  // mostly paper, a few with a breath of the card that computed them
  float d = dot(vq, vq), a = (exp(-d * 9.) + .22 * exp(-d * 2.5)) * max(0., 1. - d) * va * (1. + .35 * uLight); vec3 c = mix(uPaper, vo < .5 ? uCard0 : uCard1, .45 * step(.55, fract(vo * 7.9)));
  a = min(a, 1.); o = vec4(c * a, a * uLight);
}`

/* ---- a LoRA: two strands of glass, lit as far as the steps are made, and a ring at every layer ---- */

const TURN = LENGTH + 1.8, ROUND = SIDE * 0.75
export const COIL_VS = `${COMMON}
layout(location=0) in vec2 q;   // side, place along it. Instance 0 and 1: the strands; the others: a ring a layer
uniform float uWound, uDone, uShow, uSpin, uFlash, uTube; out vec4 ve; out float vf, vx;   // light: lit, wave, head, how visible
vec3 strand(float t, float s) { float a = t * 25.13 + s * 3.1416 + uSpin; return vec3((t - .5) * ${f(TURN)}, cos(a) * ${f(ROUND)}, sin(a) * ${f(ROUND)}); }
vec3 ring(float t, float s) { float a = t * 6.2832; return vec3(((s - 2.) / ${f(LAYERS - 1)} - .5) * ${f(LENGTH)}, cos(a) * ${f(ROUND)}, sin(a) * ${f(ROUND)}); }
void main() {
  float s = float(gl_InstanceID); bool hoop = s > 1.5;
  vec3 w = hoop ? ring(q.y, s) : strand(q.y, s), v = view(w); vec2 p = screen(v), d = screen(view(hoop ? ring(q.y + .002, s) : strand(q.y + .002, s))) - p;
  d /= max(length(d), .001);
  float t = w.x / ${f(TURN)} + .5, wave = pass(w), lit = (1. - smoothstep(uDone - .004, uDone + .004, t)) * step(.001, uDone);
  // the end that is being wound shines, and later the place the steps have reached
  float head = tip(t, uWound, 60.) * (1. - smoothstep(.97, 1.05, uWound)) + tip(t, uDone, 80.) * step(.001, uDone) * (.65 + .8 * uFlash);
  float size = max(uFocal / max(v.z, .5) * uTube, 1.1) * (hoop ? .3 + .5 * wave : 1. + .5 * wave + .6 * head);
  vf = dot(vec3(0., w.yz), uFwd); vx = q.x * 2.4;
  gl_Position = clip(p + vec2(-d.y, d.x) * vx * size, v.z);
  ve = vec4(hoop ? .1 * lit : lit * (.42 + .4 * uFlash), hoop ? wave * .9 : wave, hoop ? 0. : head, uShow * (1. - smoothstep(uWound, uWound + .01, t)) * (hoop ? .55 : 1.));
}`
export const COIL_FS = `${HEAD}${BUMP} in vec4 ve; in float vf, vx; out vec4 o; uniform float uLight, uFace, uGlow; uniform vec3 uLearn;
void main() {
  if (vf * uFace < 0.) discard;
  float x = abs(vx), aa = fwidth(vx), tube = 1. - smoothstep(1. - aa, 1. + aa, x), n = sqrt(max(0., 1. - x * x));
  float e = ve.x + ve.y * 1.15 + ve.z, halo = bump(x / 2.4) * (ve.x * .16 + ve.y * .45 + ve.z * .5), hot = min(1., ve.y * .7 + ve.z * .8) * n * n;
  if (uGlow > 0.) { o = vec4(uLearn, uLight) * (tube * (ve.x * .7 + ve.y + ve.z) + halo) * ve.w; return; }
  // a glass tube: dark inside, a bright edge, one highlight; the light in it fills it from the middle
  float spec = bump((vx + .42) / .34) * tube;
  vec3 dark = uLearn * tube * (.1 + .34 * (1. - n) * (1. - n) + e * (.35 + .75 * n)) + (hot * .75 + spec * (.14 + .34 * min(e, 1.))) * tube + uLearn * halo;
  float cover = tube * (.55 + .35 * min(e, 1.));
  float ink = tube * (.3 + .6 * min(e, 1.)) + halo * .45; vec3 pale = mix(vec3(.88), uLearn, min(1., .3 + e)) * (.8 + .25 * n) + spec * .3;
  o = mix(vec4(dark, cover), vec4(min(pale, vec3(1.)) * min(ink, 1.), min(ink, 1.)), uLight) * ve.w * (uFace > 0. ? .7 : 1.);
}`

/* ---- a knowledge pack: rays between the plates of its names and the blocks ---- */

/** From the plate of every name that is still learnt a ray flies into the blocks over it, and one comes back. `name`: the plate, how learnt; own: a number of its own. */
export const RAY_VS = `${COMMON}
layout(location=0) in vec2 q; layout(location=1) in vec4 name; layout(location=2) in float own;
uniform vec3 uBeat; uniform float uShow, uWidth; out float vx; out vec2 ve;
vec3 path(float u) {
  vec3 b = vec3(clamp(name.x * .78, ${f(-LENGTH / 2)}, ${f(LENGTH / 2)}), ${f(-SIDE / 2 + 0.15)}, clamp(name.z * .45, -2., 2.));
  float s = u * u * (3. - 2. * u); return vec3(mix(name.x, b.x, s), mix(name.y, b.y, u), mix(name.z, b.z, s));
}
void main() {
  float u = q.y; vec3 v = view(path(u)); vec2 p = screen(v), d = screen(view(path(u + .01))) - p; d /= max(length(d), .001);
  // a head of light with a tail; each ray sets off at a time of its own
  float t = (u - uBeat.x + uBeat.z * own * ${f(LATE)}) * uBeat.z, tail = exp(-t * t * (t > 0. ? 900. : 34.)), head = exp(-t * t * 700.);
  float on = uBeat.y * uShow * (1. - name.w) * (.55 + .45 * fract(own * 7.3));
  vx = q.x; ve = vec2(tail, head) * on; gl_Position = on > .004 && v.z > .5 ? clip(p + vec2(-d.y, d.x) * q.x * uWidth * (2.6 + 3.4 * tail + 3. * head), v.z) : OUT;
}`
export const RAY_FS = `${HEAD} in float vx; in vec2 ve; out vec4 o; uniform float uLight, uGlow; uniform vec3 uLearn;
void main() {
  float x = vx * vx, core = exp(-x * 34.), sleeve = exp(-x * 5.), a = core * (ve.x + .6 * ve.y) + sleeve * (.28 * ve.x + .5 * ve.y); if (uGlow > 0.) a = (core * .7 + sleeve * .35) * (ve.x + ve.y);
  o = vec4(mix(uLearn, vec3(1.), min(1., core * (.35 * ve.x + .8 * ve.y)) * (1. - uLight)) * a, a * uLight);
}`

/* ---- the haze around everything the training lights up ---- */

export const FULL_VS = `${HEAD} out vec2 vt; void main() { vec2 p = vec2(gl_VertexID == 1 ? 3. : -1., gl_VertexID == 2 ? 3. : -1.); vt = p * .5 + .5; gl_Position = vec4(p, 0., 1.); }`
export const BLUR_FS = `${HEAD} in vec2 vt; out vec4 o; uniform sampler2D uFrom; uniform vec2 uStep;
void main() {
  o = texture(uFrom, vt) * .227;
  o += (texture(uFrom, vt + uStep * 1.385) + texture(uFrom, vt - uStep * 1.385)) * .316;
  o += (texture(uFrom, vt + uStep * 3.231) + texture(uFrom, vt - uStep * 3.231)) * .0703;
}`
/** The page's own colour over all that is drawn: what is drawn after it stands out. */
export const VEIL_FS = `${HEAD} in vec2 vt; out vec4 o; uniform vec4 uVeil; void main() { o = vec4(uVeil.rgb * uVeil.a, uVeil.a); }`
export const HAZE_FS = `${HEAD} in vec2 vt; out vec4 o; uniform sampler2D uFrom, uWide; uniform float uLight;
void main() { o = (texture(uFrom, vt) * .55 + texture(uWide, vt) * .9) * (1. - .45 * uLight); }`
