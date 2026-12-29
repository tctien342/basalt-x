/** The shaders of the 3D picture (scene.ts). Colours leave them premultiplied: on the dark page light adds up, on the light one it covers. */
import { LONG } from "./benches"
import { SHIELD } from "./shield"
import { GLOW, JUMP, SHAPES } from "./arcs"
import { SHELL } from "./shell"
import { LATE, LAYERS, LENGTH, SIDE } from "./training"
import { DARTS, FLIGHT } from "./vectors"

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

/** A sandbox (benches.ts): a cube of glass, and the small ones in it. */
export const CUBE_VS = `${COMMON}
layout(location=0) in vec3 corner; layout(location=1) in vec3 normal; layout(location=2) in vec4 at; layout(location=3) in vec4 look; layout(location=4) in float work;   // at: middle, half its edge; look: colour, light
uniform float uWall;   // 0: small cubes, 1: the walls of a large one that are behind them, 2: those before them
out vec3 vl, vn, vw; flat out vec3 vk; flat out vec4 vc; flat out float vg;
void main() {
  vec3 w = at.xyz + corner * at.w, v = view(w); float faces = dot(normal, uEye - w);
  if (v.z < 1. || look.a < .005 || (abs(uWall - 1.) < .5 ? faces > 0. : faces < 0.)) { gl_Position = OUT; return; }
  gl_Position = clip(screen(v), v.z); vl = corner; vn = vk = normal; vw = w; vc = look; vg = work;
}`
export const CUBE_FS = `${HEAD} in vec3 vl, vn, vw; flat in vec3 vk; flat in vec4 vc; flat in float vg; out vec4 o; uniform float uLight, uWall, uLive; uniform vec3 uEye;
void main() {
  vec3 q = abs(vl) * (1. - abs(vk)), n = vn, e = normalize(uEye - vw); float m = max(q.x, max(q.y, q.z)), aa = fwidth(m), lit = max(dot(n, normalize(vec3(-.35, .85, .5))), 0.), a; vec3 c;
  if (uWall < .5) {
    float edge = smoothstep(.72 - aa, .8 + aa, m);
    c = uLight > .5 ? mix(vec3(1.), vc.rgb, .55 + .45 * vc.a) * (.72 + .3 * lit) : vc.rgb * (.38 + .6 * lit + .5 * edge) + vec3(.3) * vc.a * vg * (lit + .5 * edge); a = .3 + .68 * vc.a;
  } else {
    // thin glass: hardly anything but its edges, brighter at the corners, and a sheen on the walls that look up
    float wide = uWall > 1.5 ? .035 : .025, edge = smoothstep(1. - wide - 1.5 * aa, 1. - wide, m), corner = smoothstep(.55, 1., min(max(q.x, q.y), max(max(q.y, q.z), min(q.x, q.z))) * min(1., (q.x + q.y + q.z) * .5));
    float r = 1. - abs(dot(n, e)); r *= r * r;
    a = uWall > 1.5 ? edge * (.5 + .3 * corner + .2 * vg) + (1. - edge) * (.05 + .16 * r + .05 * lit + .05 * vg) : edge * .3 + (1. - edge) * (.07 + .07 * vg);
    c = mix(vc.rgb, vec3(1.), edge * .3 * vg * (1. - uLight));
  }
  a *= (uWall < .5 ? min(1., vc.a * 1.6) : vc.a) * uLive; o = vec4(c * a, a);
}`

/** The wind between a sandbox at work and the experts: a strand in a bow that turns about its way (`gustAt` in benches.ts). */
export const GUST_VS = `${COMMON}
layout(location=0) in vec2 q; layout(location=1) in vec4 from; layout(location=2) in vec4 to; layout(location=3) in vec4 look;   // from: its own number; to: how far its head is; look: colour, breadth
uniform float uWidth, uTime; out vec2 vq; out vec4 vc;
vec3 way(float u) {
  vec3 d = to.xyz - from.xyz; float far = max(length(d), .001), flat_ = max(length(d.xz), .001), g = from.w * 6.283, bow = sin(3.14159 * u), turn = u * 8. + g * 3. - uTime * 1.4;
  vec3 s = vec3(-d.z, 0., d.x) / flat_, t = cross(d, s) / far;
  return from.xyz + d * u + s * bow * (cos(g) * .16 * far + cos(turn) * .16) + t * bow * (sin(g) * .16 * far + sin(turn) * .16);
}
void main() {
  float u = clamp(to.w - ${f(LONG)} * (1. - q.y), 0., 1.), u2 = u < .99 ? u + .01 : u - .01;
  vec3 v = view(way(u)), v2 = view(way(u2)); vec2 p = screen(v), d = (screen(v2) - p) * (u < .99 ? 1. : -1.); d /= max(length(d), .001);
  gl_Position = v.z > 2. ? clip(p + vec2(-d.y, d.x) * q.x * uWidth * look.w * clamp(uFocal / v.z / 34., .7, 2.4) * 3., v.z) : OUT;
  vq = q; vc = vec4(look.rgb, (.55 + .45 * fract(from.w * 3.3)) * smoothstep(0., .05, u) * (1. - .6 * smoothstep(.93, 1., u)) * (1. - smoothstep(1., ${f(1 + LONG)}, to.w)));
}`
export const GUST_FS = `${HEAD} in vec2 vq; in vec4 vc; out vec4 o; uniform float uLight, uLive;
void main() {
  float x = vq.x * vq.x, t = vq.y, core = exp(-x * 40.), a = (core + exp(-x * 6.) * .4 * (1. - uLight * .5)) * smoothstep(0., .6, t) * (1. - smoothstep(.85, 1., t)) * vc.a * uLive;
  o = vec4(mix(vc.rgb, vec3(1.), core * .3 * (1. - uLight)) * a, a * uLight);
}`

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

/** Lightning from expert to expert inside a layer (arcs.ts), as thin as a hair: a line that breaks off to its sides and takes another way a few times while it fades. */
export const ZAP_VS = `${COMMON}
layout(location=0) in vec2 q; layout(location=1) in vec4 from; layout(location=2) in vec3 to; layout(location=3) in vec3 hue;   // from: where it sets off, and for how many seconds it has been there
uniform float uWidth; out float vx, va; out vec3 vc;
float chance(float n) { return fract(sin(n * 12.9898) * 43758.5453); }
float off(float u, float k, float seed) { float x = u * k, i = floor(x); return mix(chance(i + seed), chance(i + 1. + seed), x - i) - .5; }
vec3 way(float u, float seed) {
  // the longer the jump, the more breaks it has; each goes about as far to the side
  vec3 d = to - from.xyz; float far = length(d), breaks = clamp(floor(far * 2.6 + 1.5), 3., 8.), held = min(1., breaks * min(u, 1. - u)) * min(.5, .2 + .12 * far);
  return from.xyz + d * u + normalize(vec3(0., -d.z, d.y) + vec3(0., 1e-4, 0.)) * held * (off(u, breaks, seed) + .3 * off(u, breaks * 3., seed + 31.)) + vec3(held * .6 * off(u, breaks, seed + 67.), 0., 0.);
}
void main() {
  float age = from.w, seed = dot(to, vec3(7.1, 3.7, 9.2)) + floor(age * ${f(SHAPES)}) * 5.3, u = q.y * min(1., age / ${f(JUMP)}), left = max(0., 1. - age / ${f(GLOW)});
  vec3 v = view(way(u, seed)); vec2 d = screen(view(way(u + .02, seed))) - screen(view(way(u - .02, seed))); d /= max(length(d), .001);
  vx = q.x; va = pow(left, 1.4) * (.72 + .28 * chance(seed)); vc = hue;
  gl_Position = age > 0. && left > 0. && v.z > 2. ? clip(screen(v) + vec2(-d.y, d.x) * q.x * uWidth * clamp(uFocal / v.z / 34., .7, 2.4) * (.6 + .4 * left) * 5., v.z) : OUT;
}`
export const ZAP_FS = `${HEAD} in float vx, va; in vec3 vc; out vec4 o; uniform float uLight; uniform vec3 uPage;
void main() {
  // it covers on both pages, in a sleeve of the slot's colour (on the light page: of the page's), since among so many bright blocks light alone would not be seen
  float x = vx * vx, core = exp(-x * 90.), a = min(1., (core * 1.3 + exp(-x * 16.) * .45) * va), rim = exp(-x * 5.) * (1. - x) * mix(.78, .6, uLight) * min(1., va * 1.4) * (1. - a);
  o = vec4(mix(vc, vec3(1.), min(1., core * 1.1) * (1. - uLight)) * a + mix(vc, uPage, uLight) * rim, a + rim);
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

/* ---- search vectors: rays that go straight through all layers, and the motes they become at the ring behind the last one (vectors.ts) ---- */

export const DART_VS = `${COMMON}
layout(location=0) in vec2 q; layout(location=1) in vec4 dart;   // side and place along it; age in seconds, height, depth, a chance of its own
uniform float uShow, uWidth; out float vx, vp; flat out float vt, vs, vo;   // vp: the place along the way, vt: age, vs: how visible
void main() {
  float head = min(${f(DARTS.from)} + ${f(DARTS.speed)} * dart.x, ${f(DARTS.gate)}), x = mix(${f(DARTS.from)}, head, q.y * .5 + .5); vec3 a = vec3(${f(DARTS.from)}, dart.yz), b = vec3(head, dart.yz), v = view(vec3(x, dart.yz));
  vec2 d = screen(view(b)) - screen(view(a)); d /= max(length(d), .001);
  vx = q.x; vp = x; vt = dart.x; vo = dart.w; vs = uShow * (.7 + .3 * fract(dart.w * 7.3));
  gl_Position = dart.x < ${f(FLIGHT + 1)} && v.z > 2. ? clip(screen(v) + vec2(-d.y, d.x) * q.x * uWidth * clamp(uFocal / max(v.z, .5) / 34., .7, 2.4) * 5., v.z) : OUT;
}`
export const DART_FS = `${HEAD} in float vx, vp; flat in float vt, vs, vo; out vec4 o; uniform float uLight; uniform vec3 uPaper, uCard0, uCard1;
void main() {
  // the head passes and its way fades behind it: first the sleeve of light, last a thread as thin as a hair
  float since = max(0., vt - (vp - ${f(DARTS.from)}) / ${f(DARTS.speed)}), x = vx * vx, hot = exp(-since * 26.), glow = exp(-since * 9.), thread = exp(-since * 4.2);
  float come = smoothstep(${f(DARTS.from)}, ${f(DARTS.from + 5)}, vp), core = exp(-x * mix(260., 90., hot)), sleeve = exp(-x * 9.) * (.16 * glow + .3 * hot);
  core *= .6 * thread + .4 * hot; float a = min(1., (core + sleeve * (1. + .6 * uLight)) * come * vs) * smoothstep(1., .8, abs(vx));
  // white as light is on the dark page, in the colour of a card where it covers
  vec3 card = mix(uCard0, uCard1, step(.5, vo)), c = mix(mix(uPaper, card, .6), mix(card, uPaper, .25), uLight); c = mix(c, uPaper, core / max(core + sleeve, .001) * (1. - .8 * uLight));
  o = vec4(c * a, a * uLight);
}`

/** The motes of a ray: thrown on by its speed, held by the air, they float at the ring and go out one by one. */
export const MOTE_VS = `${COMMON}
layout(location=0) in vec2 q; layout(location=1) in vec4 dart;
uniform float uShow; out vec2 vq; out float va; flat out float vo;
void main() {
  float n = float(gl_InstanceID % ${DARTS.motes}), own = fract(dart.w * 13.7 + n * .377), two = fract(own * 9.31 + .17), t = dart.x - ${f(FLIGHT)}, life = ${f(DARTS.life)} * (n < .5 ? .8 + .2 * two : .4 + .5 * two);
  float held = 1. - exp(-t * (1.7 + own)), a = atan(dart.z, dart.y) + (own - .5) * .9 + t * (.1 + .08 * two), r = ${f(DARTS.ring)} * (n < .5 ? .9 + .16 * two : .55 + .6 * two);
  vec3 seat = vec3(${f(DARTS.gate)} + .15 + 1.5 * two * two + t * .05, cos(a) * r, sin(a) * r);
  seat += vec3(sin(t * .9 + own * 40.) * .1, sin(t * 1.1 + own * 60.) * .13, cos(t * .8 + own * 50.) * .13) * held;
  vec3 v = view(mix(vec3(${f(DARTS.gate)}, dart.yz), seat, held));
  float burst = n < .5 ? exp(-t * 11.) : 0., out_ = 1. - smoothstep(.3, 1., t / life), size = clamp(uFocal / max(v.z, .5) * .05, 1., 3.4) * ((n < .5 ? 1.35 + .5 * own : .55 + .45 * own) * (.55 + .45 * out_) + 2.6 * burst) * 4.;
  vq = q; vo = own; va = uShow * (out_ * (n < .5 ? .95 : .7) * (.78 + .22 * sin(t * (2. + 2. * own) + own * 40.)) + burst);
  gl_Position = t > 0. && t < life && v.z > 2. ? clip(screen(v) + q * size, v.z) : OUT;
}`
export const MOTE_FS = `${HEAD} in vec2 vq; in float va; flat in float vo; out vec4 o; uniform float uLight; uniform vec3 uPaper, uCard0, uCard1;
void main() {
  // mostly white, half of them with a breath of a card's colour; on the light page all have it
  float d = dot(vq, vq), a = min(1., (exp(-d * 26.) + .34 * exp(-d * 4.5)) * max(0., 1. - d) * va * (1. + .35 * uLight)); vec3 c = mix(uPaper, vo < .5 ? uCard0 : uCard1, max(.45 * step(.5, fract(vo * 7.9)), .75 * uLight));
  o = vec4(c * a, a * uLight);
}`

/* ---- heat: embers that rise from the blocks of what is throttled ---- */

export const EMBER_VS = `${COMMON}
layout(location=0) in vec2 q; layout(location=1) in vec4 at; layout(location=2) in float life;   // at: the block it leaves, its chance
out vec2 vq; out float va; flat out float vl;
void main() {
  float own = at.w, two = fract(own * 9.31 + .17), t = life;
  vec3 p = at.xyz + vec3((own - .5) * .5, .15, (two - .5) * .6);   // anywhere on the top of its block, then up, drifting
  p += vec3(sin(t * 7. + own * 40.) * .22 * t, t * (1.5 + 1.9 * two), cos(t * 6. + two * 50.) * .22 * t);
  vec3 v = view(p); float size = clamp(uFocal / max(v.z, .5) * .05, 1., 3.2) * (.7 + .9 * fract(own * 7.3)) * (1. - .55 * t) * 3.6;
  vq = q; vl = t; va = smoothstep(0., .06, t) * (1. - smoothstep(.5, 1., t)) * (.7 + .3 * sin(t * 40. + own * 60.));
  gl_Position = v.z > 2. ? clip(screen(v) + q * size, v.z) : OUT;
}`
export const EMBER_FS = `${HEAD} in vec2 vq; in float va; flat in float vl; out vec4 o; uniform float uLight; uniform vec3 uCore, uRed;
void main() {
  // hot in the middle while it is young, red as it cools
  float d = dot(vq, vq), core = exp(-d * 22.), a = min(1., (core + .38 * exp(-d * 4.)) * max(0., 1. - d) * va * (1. + .4 * uLight));
  vec3 c = mix(uRed, uCore, (1. - vl) * (.35 + .65 * core)); c = mix(c, vec3(1.), core * (1. - vl) * .45 * (1. - uLight));
  o = vec4(c * a, a * uLight);
}`

/* ---- the device guard: a wall of hexagons across the pipe ---- */

const WALL = SIDE * 0.78
export const SHIELD_VS = `${COMMON}
layout(location=0) in vec2 q; uniform float uEnd; out vec2 vq;   // uEnd: x of the ring
void main() { vq = q * 1.06; vec3 v = view(vec3(uEnd, vq.y * ${f(WALL)}, vq.x * ${f(WALL)})); gl_Position = clip(screen(v), v.z); }`
export const SHIELD_FS = `${HEAD} in vec2 vq; out vec4 o; uniform float uLight, uShow, uTime, uSpin, uHole; uniform vec3 uWarn, uHue[${SLOTS}]; uniform vec4 uHit[${SHIELD.hits}];   // z, y, age 0..1 (below 0: none), slot
const vec2 S = vec2(1., 1.7320508);
// the place in its cell, and the cell's middle
vec4 hex(vec2 p) { vec4 c = floor(vec4(p, p - vec2(.5, S.y * .5)) / S.xyxy) + .5; vec4 h = vec4(p - c.xy * S, p - vec2(.5, S.y * .5) - c.zw * S); return dot(h.xy, h.xy) < dot(h.zw, h.zw) ? vec4(h.xy, p - h.xy) : vec4(h.zw, p - h.zw); }
void main() {
  float r = length(vq); if (r > 1.06) discard;
  const float K = ${f(SHIELD.cells)};
  // the web turns with its ring
  mat2 turn = mat2(cos(uSpin), sin(uSpin), -sin(uSpin), cos(uSpin)); vec2 p = turn * vq;
  vec4 h = hex(p * K); vec2 a = abs(h.xy), m = h.zw / K; float edge = .5 - max(a.x, dot(a, S * .5)), own = fract(sin(dot(floor(h.zw * 4. + .5), vec2(12.99, 78.23))) * 43758.5), aa = max(fwidth(edge), .001), far = length(m);
  // it spreads from the rim inwards, cell by cell, as far as uHole
  float shut = smoothstep(uHole - .04, uHole + .1, far + (own - .5) * .14) * (1. - smoothstep(.97, 1., r)), lip = exp(-pow((far - uHole - .08) * 7., 2.));
  float wire = 1. - smoothstep(.02, .035 + aa, edge), sheen = exp(-edge * 9.), breath = .5 + .5 * sin(uTime * (1.1 + own) + own * 40.), wave = exp(-pow((1. - far - fract(uTime * .35) * .9) * 7., 2.));
  vec3 light = uWarn * (wire * (.4 + .5 * wave + .35 * lip) + sheen * .2 + .05 + .13 * breath * breath + .16 * wave);
  float cover = wire * (.5 + .4 * wave) + sheen * .2 + .07 + .1 * breath * breath + .1 * wave, hot = 0.;
  // what strikes it: the cells there flare in the colour of its slot, and a ring runs out from them
  for (int i = 0; i < ${SHIELD.hits}; i++) {
    vec4 s = uHit[i]; if (s.z < 0.) continue;
    float d = length(m - turn * s.xy / ${f(WALL)}), go = 1. - s.z, ring = exp(-pow((d - s.z * .7) * 9., 2.)) * go, flare = exp(-d * d * 34.) * go * go, much = (ring * .4 + flare * .8) / (1. + hot * 1.6) * (.3 + .7 * max(wire, sheen));
    light += mix(uHue[int(s.w)], vec3(1.), flare * .35 * (1. - uLight)) * much; cover += much; hot += much;
  }
  // the ring itself burns, and two sparks run round on it
  float arc = atan(p.y, p.x), run = pow(.5 + .5 * cos(arc * 2. - uTime * 2.2), 14.), band = exp(-pow((r - 1.) * 34., 2.)), halo = exp(-pow((r - 1.) * 11., 2.)), rim = (band * (.55 + .9 * run) + halo * (.1 + .35 * run)) * min(1., uShow * 4.);
  light = light * shut + (uWarn + (1. - uLight) * .35 * run * band) * rim; cover = min(1., cover * shut + rim);
  float all = smoothstep(0., .1, uShow) * (.75 + .25 * uShow);
  o = uLight > .5 ? vec4(light / max(cover, .3) * min(cover, 1.) * all, cover * all) : vec4(light * all, 0.);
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
