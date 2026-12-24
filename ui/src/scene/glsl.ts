/** The shaders of the 3D picture (scene.ts). Colours leave them premultiplied: on the dark page light adds up, on the light one it covers. */
import { CELL, LAYERS, LENGTH, SIDE } from "./training"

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
layout(location=4) in vec4 by;   // of a lent card: the way to the deck, 1
uniform vec3 uHalf; uniform float uLive, uLent; uniform int uPart;   // part: 0 all, 1 the deck, 2 the pipe
uniform float uBowl;   // 1: the plates of the n-gram table, each turned to where by points
out vec3 vl, vn, vw; flat out vec3 vk; flat out vec4 vc; flat out vec4 vg;
#ifdef MOODS
uniform vec3 uSweep; uniform float uDim, uBreath, uFull; flat out vec3 vs;   // vs: how far it sleeps, how solid it is, the light that goes along
#endif
void main() {
  if (uPart > 0 && (uPart == 1) != (by.w > .5)) { gl_Position = OUT; return; }
  // the wave of each slot at work: a steep front and a longer tail, layer after layer; what it reaches swells and takes its colour
  float x = at.x / ${f(LENGTH)} + .5, sum = 0., top = 0.; vec3 tint = vec3(0.);
  float gone = by.w * smoothstep(0., 1., clamp(uLent * 1.8 - .8 * x, 0., 1.));   // the first layer leaves first
  for (int i = 0; i < N; i++) {
    if (uSlot[i].y < .004) continue;
    float d = x - fract(uSlot[i].x + float(i) * .27) * 1.8 + .4, g = exp(-d * d * (d > 0. ? 420. : 90.)) * uSlot[i].y * (1. - gone);
    sum += g; top = max(top, g); tint += g * uHue[i];
  }
  vec3 home = at + by.xyz * gone + vec3(0., 0., 2.2) * sin(gone * 3.1416);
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
  float t = pass(home) * mix(1., by.w, min(1., uLent * 2.)); sum += t; top = max(top, t); tint += t * uLearn;
  vec3 off = corner * uHalf * (1. + .38 * top), n = normal;
  if (uBowl > .5) {
    // turned about the upright line too, so that its sides follow its ring
    vec3 k = normalize(vec3(-at.z * 1.85, 1e-4, at.x)); k = normalize(k - by.xyz * dot(k, by.xyz)); mat3 m = mat3(k, by.xyz, cross(k, by.xyz)); off = m * off; n = m * n;
  }
  vec3 w = home + off, v = view(w);
  if (dot(n, uEye - w) < 0.) { gl_Position = OUT; return; }   // a face that looks away is not drawn at all
  gl_Position = clip(screen(v), v.z); vl = corner; vn = n; vk = normal; vw = w;
  vec3 c = mix(look.rgb, uLearn, .8 * gone); c = mix(vec3(dot(c, vec3(.33))), c, (.2 + .8 * uLive) * (1. - .6 * dim));
  float heat = (.1 + .9 * pow(look.a, 1.2)) * (.2 + .8 * uLive) * (1. - .85 * dim);
  vc = vec4(c, mix(heat, .3, gone)); vg = vec4(tint / max(sum, 1e-3), top);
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
export const WIND_FS = `${HEAD} in vec2 vq; in vec4 vc; out vec4 o; uniform float uLight;
void main() {
  float x = abs(vq.x), t = vq.y, taper = smoothstep(0., .6, t) * (1. - smoothstep(.75, 1., t));
  float core = exp(-x * x * 40.), glow = exp(-x * x * 6.) * .4 * (1. - uLight * .5), a = (core + glow) * taper * vc.a;
  o = vec4(mix(vc.rgb, vec3(1.), core * .25 * (1. - uLight)) * a, a * uLight);
}`

export const LINE_VS = `${COMMON}
layout(location=0) in vec4 p; uniform float uSpin, uDrop; out float va;   // xyz, strength (negative: turns with uSpin)
void main() {
  vec3 w = p.xyz; if (p.w < 0.) { float c = cos(uSpin), s = sin(uSpin); if (w.x > 0.) s = -s; w.yz = mat2(c, s, -s, c) * w.yz; }
  w.y -= uDrop;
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

/* ---- a knowledge pack: the table under the pipe, a cell a name ---- */

const GRID = `
float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
/** The cells of the table at a place in it. */
float cell(vec2 p) {
  vec2 c = p / ${f(CELL)}, a = max(fwidth(c), 1e-4), d = abs(fract(c) - .5), s = 1. - smoothstep(vec2(.36) - a, vec2(.36) + a, d);
  return mix(s.x * s.y, .5, smoothstep(.35, .9, max(a.x, a.y)));
}
`
export const TABLE_VS = `${COMMON}
layout(location=0) in vec2 q; uniform float uFloor; out vec2 vp;
void main() { vec3 w = vec3(q.x * 15., uFloor, q.y * 9.5), v = view(w); vp = w.xz; gl_Position = clip(screen(v), max(v.z, .5)); }`
export const TABLE_FS = `${HEAD} in vec2 vp; out vec4 o; uniform float uLight, uTable, uRound, uShow; uniform vec3 uLearn, uColor, uBeat; ${BUMP}${GRID}
void main() {
  float r = length(vp / vec2(14.5, 9.)); if (r > min(1., uTable * 1.25)) discard;
  float far = 1. - smoothstep(.45, 1., r), h = hash(floor(vp / ${f(CELL)}));
  // it is laid out from the middle; a finished round goes through it as one ring; the light that leaves and comes back warms it
  float edge = bump((r - uTable * 1.25 + .06) * 9.) * (1. - smoothstep(.8, 1., uTable)), ring = bump((r - (1. - uRound) * 1.25) * 5.) * uRound, near = bump(uBeat.x * 1.6) * uBeat.y * bump(r * 1.3);
  float e = .07 + .2 * h * h * h + edge * .7 + (ring * .7 + near * .3) * (.45 + .55 * h);
  o = vec4(mix(uColor, uLearn, clamp(.3 + 2.4 * (ring + near) + edge, 0., 1.)), uLight) * e * cell(vp) * far * uShow;
}`

/** A name: x and z of its cell, how learnt it is, what is left of its burst; a number of its own. */
const NAME = `${COMMON}
layout(location=0) in vec2 q; layout(location=1) in vec4 name; layout(location=2) in float own;
uniform float uFloor, uShow, uTable; uniform vec3 uBeat;
float beat(float u) { float d = (u - uBeat.x + uBeat.z * own * .22) * uBeat.z; return exp(-d * d * (d > 0. ? 260. : 9.)) * uBeat.y; }
float there() { return uShow * smoothstep(0., .15, uTable * 1.25 - length(name.xy / vec2(14.5, 9.))); }
`
export const SPOT_VS = `${NAME} out vec2 vp, vm; out vec4 vs;
void main() {
  vec3 w = vec3(name.x + q.x * 1.9, uFloor + .01, name.y + q.y * 1.9), v = view(w); vp = w.xz; vm = name.xy; gl_Position = clip(screen(v), max(v.z, .5));
  vs = vec4(name.z, name.w, beat(0.) * (1. - name.z), there());
}`
export const SPOT_FS = `${HEAD} in vec2 vp, vm; in vec4 vs; out vec4 o; uniform float uLight, uGlow; uniform vec3 uLearn; ${GRID}
void main() {
  vec2 d = vp - vm; float r = length(d), box = max(abs(d.x), abs(d.y)), aa = fwidth(box);
  float own = 1. - smoothstep(.2 - aa, .2 + aa, box), rim = own * smoothstep(.13 - aa, .13 + aa, box);
  // open: only the outline of its cell; learnt: full, and the cells around it share its light; just learnt: a ring runs out
  float grid = cell(vp), halo = exp(-r * r * 3.2) * (.5 * vs.x + .7 * vs.z), wave = exp(-pow((r - (1. - vs.y) * 1.7) * 5., 2.)) * vs.y;
  float e = own * (.95 * vs.x + .35 * vs.z) + rim * (.75 - .3 * vs.x) + (halo + wave * 1.3) * grid * (1. - own);
  o = vec4(mix(uLearn, vec3(1.), own * (.35 * vs.x + .6 * vs.y) * (1. - uLight)), uLight) * min(e, 1.4) * vs.w * (uGlow > 0. ? .7 : 1.);
}`
/** Over a learnt name stands a column of light. */
export const BEAM_VS = `${NAME} out vec2 vq; out float va;
void main() {
  float tall = 1.9 * name.z * (.7 + .6 * own) + 2.6 * name.w, up = q.y * .5 + .5; vec3 v = view(vec3(name.x, uFloor + up * tall, name.y)); vec2 p = screen(v);
  p.x += q.x * uFocal / max(v.z, .5) * (.17 + .12 * name.w); gl_Position = tall > .01 ? clip(p, v.z) : OUT; vq = vec2(q.x, up); va = (.75 * name.z + .7 * name.w) * there();
}`
export const BEAM_FS = `${HEAD} in vec2 vq; in float va; out vec4 o; uniform float uLight, uGlow; uniform vec3 uLearn;
void main() {
  float x = vq.x * vq.x, a = (exp(-x * 60.) + exp(-x * 7.) * .3) * pow(1. - vq.y, 1.4) * va * (uGlow > 0. ? .6 : 1.);
  o = vec4(mix(uLearn, vec3(1.), exp(-x * 60.) * .4 * (1. - uLight)) * a, a * uLight);
}`
/** From every name a thread goes up to the layers over it. The light runs on the threads of the names that are still learnt. */
export const THREAD_VS = `${NAME} uniform float uUnder, uWidth, uHold; out float vx; out vec2 ve;
vec3 path(float u) {
  vec3 a = vec3(name.x, uFloor, name.y), b = vec3(clamp(name.x * .72, ${f(-LENGTH / 2)}, ${f(LENGTH / 2)}), uUnder, clamp(name.y * .42, -2., 2.));
  float s = u * u * (3. - 2. * u); return vec3(mix(a.x, b.x, s), mix(a.y, b.y, u), mix(a.z, b.z, s));
}
void main() {
  float u = q.y; vec3 v = view(path(u)); vec2 p = screen(v), d = screen(view(path(u + .01))) - p; d /= max(length(d), .001);
  float b = beat(u) * (1. - name.z); vx = q.x; ve = vec2((mix(.13, .045, name.z) + uHold * .1 * (1. - name.z)) * (1. - .5 * u), b) * there();
  gl_Position = clip(p + vec2(-d.y, d.x) * q.x * uWidth * (3. + 3. * b), v.z);
}`
export const THREAD_FS = `${HEAD} in float vx; in vec2 ve; out vec4 o; uniform float uLight, uGlow; uniform vec3 uLearn;
void main() {
  float x = vx * vx, core = exp(-x * 30.), a = core * (ve.x + ve.y) + exp(-x * 5.) * ve.y * .35; if (uGlow > 0.) a = (core * .8 + .3 * exp(-x * 5.)) * ve.y;
  o = vec4(mix(uLearn, vec3(1.), core * ve.y * .6 * (1. - uLight)) * a, a * uLight);
}`

/* ---- the haze around everything the training lights up ---- */

export const FULL_VS = `${HEAD} out vec2 vt; void main() { vec2 p = vec2(gl_VertexID == 1 ? 3. : -1., gl_VertexID == 2 ? 3. : -1.); vt = p * .5 + .5; gl_Position = vec4(p, 0., 1.); }`
export const BLUR_FS = `${HEAD} in vec2 vt; out vec4 o; uniform sampler2D uFrom; uniform vec2 uStep;
void main() {
  o = texture(uFrom, vt) * .227;
  o += (texture(uFrom, vt + uStep * 1.385) + texture(uFrom, vt - uStep * 1.385)) * .316;
  o += (texture(uFrom, vt + uStep * 3.231) + texture(uFrom, vt - uStep * 3.231)) * .0703;
}`
export const HAZE_FS = `${HEAD} in vec2 vt; out vec4 o; uniform sampler2D uFrom, uWide; uniform float uLight;
void main() { o = (texture(uFrom, vt) * .55 + texture(uWide, vt) * .9) * (1. - .45 * uLight); }`
