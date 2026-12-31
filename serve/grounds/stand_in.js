// Runs a background's code (check.py) in a browser that has no pixels: a canvas context that notes what is asked of it. The page begins with this; the code is handed to `ground$begin`.
// Each run says a line on the console, "basalt-touched {json}": {run, w, h, cards, ms, read} and {error, line} or {hash, paints, flat, words, corners}. `read`: it looked at pixels, which are all empty here.
"use strict"
var ground$begin = (() => {
  const say = console.log.bind(console), RealDate = Date, clock = performance.now.bind(performance)
  let ticks = 0, read = false
  const refuse = (name, text) => { const e = new Error(text); e.name = name; return e }
  const seenAs = (m) => (m.word$ ??= word(m))
  const finite = (what, ...ns) => { for (const n of ns) if (!Number.isFinite(+n)) throw new TypeError(`Failed to execute ${what}: The provided double value is non-finite.`) }
  const whole = (what, n) => { if (!Number.isFinite(+n) || +n < 0) throw new TypeError(`Failed to construct '${what}': Value is not a size`); return Math.floor(+n) }
  const COLOR = /NaN|undefined|null|Infinity|^\s*$|^\s*#(?!(?:[0-9a-f]{3,4}|[0-9a-f]{6}|[0-9a-f]{8})\s*$)/i
  const word = (v) => typeof v === "number" ? String(Math.round(v * 1e4) / 1e4) : v && typeof v === "object" ? (v.hash$ ? "@" + v.hash$() : Array.isArray(v) ? "[" + v.map(word).join() + "]" : "{" + Object.keys(v).map((k) => k + ":" + word(v[k])).join() + "}") : String(v)
  class Ink { constructor() { this.n = 2166136261 } add(s) { let n = this.n; for (let i = 0; i < s.length; i++) n = Math.imul(n ^ s.charCodeAt(i), 16777619); this.n = n } hash$() { return (this.n >>> 0).toString(36) } }
  const by = (m, x, y) => [m[0] * x + m[2] * y + m[4], m[1] * x + m[3] * y + m[5]]
  const times = (m, n) => [m[0] * n[0] + m[2] * n[1], m[1] * n[0] + m[3] * n[1], m[0] * n[2] + m[2] * n[3], m[1] * n[2] + m[3] * n[3], m[0] * n[4] + m[2] * n[5] + m[4], m[1] * n[4] + m[3] * n[5] + m[5]]
  const matrix = (m) => m && typeof m === "object" ? ["a", "b", "c", "d", "e", "f"].map((k, i) => +(m[k] ?? [1, 0, 0, 1, 0, 0][i])) : [1, 0, 0, 1, 0, 0]

  /** The box round a path, and what was asked of it. `m`: the transform at the time of asking. */
  class Way {
    constructor() { this.clear() }
    clear() { this.ink = new Ink(); this.box = [Infinity, Infinity, -Infinity, -Infinity] }
    to(m, x, y) { const [a, b] = by(m, +x, +y); if (!Number.isFinite(a) || !Number.isFinite(b)) return; const o = this.box; if (a < o[0]) o[0] = a; if (b < o[1]) o[1] = b; if (a > o[2]) o[2] = a; if (b > o[3]) o[3] = b }
    around(m, x, y, rx, ry) { const r = Math.max(rx, ry); for (const [i, j] of [[-r, -r], [r, -r], [r, r], [-r, r]]) this.to(m, +x + i, +y + j) }
    do(m, name, args) {
      this.ink.add(name + word(args) + seenAs(m))
      if (name === "moveTo" || name === "lineTo") this.to(m, args[0], args[1])
      else if (name === "quadraticCurveTo" || name === "bezierCurveTo") for (let i = 0; i < args.length; i += 2) this.to(m, args[i], args[i + 1])
      else if (name === "rect" || name === "roundRect") { const [x, y, w, h] = args; for (const [i, j] of [[0, 0], [w, 0], [w, h], [0, h]]) this.to(m, +x + +i, +y + +j) }
      else if (name === "arc") { if (args[2] < 0) throw refuse("IndexSizeError", `Failed to execute 'arc': The radius provided (${args[2]}) is negative.`); this.around(m, args[0], args[1], args[2], args[2]) }
      else if (name === "ellipse") { if (args[2] < 0 || args[3] < 0) throw refuse("IndexSizeError", "Failed to execute 'ellipse': The radius provided is negative."); this.around(m, args[0], args[1], args[2], args[3]) }
      else if (name === "arcTo") { if (args[4] < 0) throw refuse("IndexSizeError", `Failed to execute 'arcTo': The radius provided (${args[4]}) is negative.`); this.to(m, args[0], args[1]); this.to(m, args[2], args[3]) }
    }
    add(way, m) { this.ink.add(way.ink.hash$() + seenAs(m)); const o = way.box; if (o[0] === -Infinity) this.box = [...o]; else if (o[0] <= o[2]) for (const [x, y] of [[o[0], o[1]], [o[2], o[1]], [o[2], o[3]], [o[0], o[3]]]) this.to(m, x, y) }
  }
  const STEPS = ["moveTo", "lineTo", "quadraticCurveTo", "bezierCurveTo", "rect", "roundRect", "arc", "ellipse", "arcTo", "closePath"], LEAST = { moveTo: 2, lineTo: 2, quadraticCurveTo: 4, bezierCurveTo: 6, rect: 4, roundRect: 4, arc: 5, ellipse: 7, arcTo: 5, closePath: 0 }
  const enough = (name, args) => { if (args.length < LEAST[name]) throw new TypeError(`Failed to execute '${name}': ${LEAST[name]} arguments required, but only ${args.length} present.`) }

  class Path2DStand {
    constructor(from) { this.way$ = new Way(); if (from instanceof Path2DStand) this.way$.add(from.way$, matrix()); else if (typeof from === "string") this.way$.do(matrix(), "path", [from]), this.way$.box = [-Infinity, -Infinity, Infinity, Infinity] }     // words of a path are not read: they may be anywhere
    addPath(path, m) { this.way$.add(path.way$, matrix(m)) }
    hash$() { return this.way$.ink.hash$() }
  }
  for (const name of STEPS) Path2DStand.prototype[name] = function (...args) { enough(name, args); this.way$.do(matrix(), name, args) }

  class ImageDataStand {
    constructor(a, b, c) {
      const from = a && typeof a === "object" ? a : null, w = whole("ImageData", from ? b : a)
      const h = from ? c === undefined ? from.length / 4 / w : whole("ImageData", c) : whole("ImageData", b)
      if (!w || !h) throw refuse("IndexSizeError", "Failed to construct 'ImageData': The source width or height is zero")
      if (from && from.length !== w * h * 4) throw refuse("IndexSizeError", "Failed to construct 'ImageData': The input data length is not equal to (4 * width * height)")
      this.width = w; this.height = h; this.data = from ?? new Uint8ClampedArray(w * h * 4); this.colorSpace = "srgb"
    }
    hash$() { const ink = new Ink(), d = this.data, step = Math.max(1, Math.floor(d.length / 5000)); let s = ""; for (let i = 0; i < d.length; i += step) s += String.fromCharCode(d[i]); ink.add(s + d.length); return ink.hash$() }
  }

  const gradient = (what, args) => {
    finite(what, ...args)
    const ink = new Ink(); ink.add(what + word(args))
    return { addColorStop(at, color) {
      finite("'addColorStop' on 'CanvasGradient'", at)
      if (at < 0 || at > 1) throw refuse("IndexSizeError", `Failed to execute 'addColorStop' on 'CanvasGradient': The provided value (${at}) is outside the range (0.0, 1.0).`)
      if (COLOR.test(String(color))) throw refuse("SyntaxError", `Failed to execute 'addColorStop' on 'CanvasGradient': The value provided ('${color}') could not be parsed as a color.`)
      ink.add(word([at, color]))
    }, hash$: () => ink.hash$() }
  }
  const PLAIN = { fillStyle: "#000000", strokeStyle: "#000000", globalAlpha: 1, globalCompositeOperation: "source-over", lineWidth: 1, lineCap: "butt", lineJoin: "miter", miterLimit: 10, lineDashOffset: 0, shadowBlur: 0, shadowColor: "rgba(0, 0, 0, 0)",
    shadowOffsetX: 0, shadowOffsetY: 0, filter: "none", imageSmoothingEnabled: true, imageSmoothingQuality: "low", font: "10px sans-serif", textAlign: "start", textBaseline: "alphabetic", direction: "ltr", letterSpacing: "0px", wordSpacing: "0px", fontKerning: "auto", fontStretch: "normal", fontVariantCaps: "normal", textRendering: "auto", lang: "inherit" }

  /** A context for a canvas of these pixels. `seen`: what was painted, by the box of each thing. */
  function context(canvas, m) {
    const start = m, seen = { ink: new Ink(), paints: 0, flat: null, words: 0, corners: [false, false, false, false] }, way = new Way(), kept = []
    let set = { ...PLAIN }, dash = []
    const paint = (box, plain) => {
      seen.paints++
      seen.flat = seen.paints === 1 && plain
      if (set.globalAlpha > 0) [[0.5, 0.5], [canvas.width - 0.5, 0.5], [canvas.width - 0.5, canvas.height - 0.5], [0.5, canvas.height - 0.5]].forEach(([x, y], i) => { if (box[0] <= x && x <= box[2] && box[1] <= y && y <= box[3]) seen.corners[i] = true })
    }
    const note = (name, args) => seen.ink.add(name + word(args) + seenAs(m))
    const boxOf = (x, y, w, h, t = m) => { const one = new Way(); for (const [i, j] of [[0, 0], [w, 0], [w, h], [0, h]]) one.to(t, +x + +i, +y + +j); return one.box }
    const wide = (o) => { const by = set.lineWidth * Math.max(Math.hypot(m[0], m[1]), Math.hypot(m[2], m[3])) / 2; return [o[0] - by, o[1] - by, o[2] + by, o[3] + by] }     // a line may be as broad as the picture
    const solid = (style) => typeof style === "string"
    const pathOf = (args) => { if (args[0] instanceof Path2DStand) { const w = new Way(); w.add(args[0].way$, m); return w } if (args[0] !== undefined && typeof args[0] !== "string") throw new TypeError("Failed to execute 'fill': parameter 1 is not of type 'Path2D'."); return way }
    const target = {
      canvas,
      save() { kept.push([set, m, dash]); set = { ...set } }, restore() { if (kept.length) [set, m, dash] = kept.pop() },
      scale(a, b) { m = times(m, [+a, 0, 0, +b, 0, 0]) }, translate(a, b) { m = times(m, [1, 0, 0, 1, +a, +b]) }, rotate(a) { const c = Math.cos(a), s = Math.sin(a); m = times(m, [c, s, -s, c, 0, 0]) },
      transform(...n) { m = times(m, n.map(Number)) }, setTransform(...n) { m = n.length > 1 ? n.map(Number) : matrix(n[0]) }, resetTransform() { m = matrix() },
      getTransform() { const [a, b, c, d, e, f] = m; return { a, b, c, d, e, f, m11: a, m12: b, m21: c, m22: d, m41: e, m42: f, is2D: true } },
      reset() { set = { ...PLAIN }; m = matrix(); dash = []; kept.length = 0; way.clear() },
      beginPath() { way.clear() }, clip(...args) { note("clip", args) },
      fill(...args) { const w = pathOf(args); note("fill", [w.ink.hash$(), set.fillStyle, set.globalAlpha, set.globalCompositeOperation]); paint(w.box, solid(set.fillStyle)) },
      stroke(...args) { const w = pathOf(args); note("stroke", [w.ink.hash$(), set.strokeStyle, set.globalAlpha, set.lineWidth]); paint(wide(w.box), false) },
      fillRect(x, y, w, h) { note("fillRect", [x, y, w, h, set.fillStyle, set.globalAlpha]); paint(boxOf(x, y, w, h), solid(set.fillStyle)) },
      strokeRect(...args) { note("strokeRect", [args, set.strokeStyle]); paint([Infinity, 0, 0, 0], false) }, clearRect(...args) { note("clearRect", args) },
      fillText(...args) { seen.words++; note("fillText", args); paint([Infinity, 0, 0, 0], false) }, strokeText(...args) { seen.words++; note("strokeText", args); paint([Infinity, 0, 0, 0], false) },
      measureText: (s) => ({ width: String(s).length * 5, actualBoundingBoxAscent: 8, actualBoundingBoxDescent: 2, actualBoundingBoxLeft: 0, actualBoundingBoxRight: String(s).length * 5, fontBoundingBoxAscent: 9, fontBoundingBoxDescent: 2 }),
      createLinearGradient: (...args) => gradient("'createLinearGradient'", args.slice(0, 4)), createConicGradient: (...args) => gradient("'createConicGradient'", args.slice(0, 3)),
      createRadialGradient(...args) { finite("'createRadialGradient'", ...args); if (args[2] < 0 || args[5] < 0) throw refuse("IndexSizeError", "Failed to execute 'createRadialGradient': A radius is less than 0."); return gradient("'createRadialGradient'", args) },
      createPattern(image, how) { picture("createPattern", image); return { setTransform() {}, hash$: () => image.hash$() + how } },
      drawImage(image, ...n) {
        picture("drawImage", image); finite("'drawImage'", ...n)
        const [x, y, w, h] = n.length >= 8 ? n.slice(4) : [n[0], n[1], n[2] ?? image.width, n[3] ?? image.height]
        note("drawImage", [image, n, set.globalAlpha, set.globalCompositeOperation]); paint(boxOf(x, y, w, h), false)
      },
      createImageData: (a, b) => a instanceof ImageDataStand ? new ImageDataStand(a.width, a.height) : new ImageDataStand(Math.abs(a), Math.abs(b)),
      getImageData(x, y, w, h) { read = true; finite("'getImageData'", x, y, w, h); return new ImageDataStand(Math.abs(w), Math.abs(h)) },
      putImageData(data, x, y) { if (!(data instanceof ImageDataStand)) throw new TypeError("Failed to execute 'putImageData': parameter 1 is not of type 'ImageData'."); finite("'putImageData'", x, y); note("putImageData", [data, x, y]); paint(boxOf(x, y, data.width, data.height, matrix()), false) },
      setLineDash(d) { dash = [...d] }, getLineDash: () => [...dash], isPointInPath: () => !(read = true), isPointInStroke: () => !(read = true), getContextAttributes: () => ({ alpha: true }), isContextLost: () => false,
    }
    for (const name of STEPS) target[name] = (...args) => { enough(name, args); way.do(m, name, args) }
    const x = new Proxy(target, { get: (t, k) => (k in t ? t[k] : set[k]), set(t, k, v) { if (k in PLAIN) { if (typeof PLAIN[k] !== "number" || Number.isFinite(+v)) set[k] = typeof PLAIN[k] === "number" ? +v : v; seen.ink.add(String(k) + word(v)) } else if (!(k in t)) t[k] = v; return true }, has: (t, k) => k in t || k in PLAIN })
    return { x, seen }
  }
  function picture(what, image) {
    if (!(image instanceof OffscreenCanvasStand)) throw new TypeError(`Failed to execute '${what}': The provided value is not a canvas.`)
    if (!image.width || !image.height) throw refuse("InvalidStateError", `Failed to execute '${what}': The image argument is a canvas element with a width or height of 0.`)
  }
  class OffscreenCanvasStand {
    constructor(w, h) { this.width = whole("OffscreenCanvas", w); this.height = whole("OffscreenCanvas", h); this.held$ = null }
    getContext(kind) { return kind === "2d" ? (this.held$ ??= context(this, matrix())).x : null }
    transferToImageBitmap() { return this }
    hash$() { return this.width + "x" + this.height + (this.held$?.seen.ink.hash$() ?? "") }
  }
  class DateStand extends RealDate { constructor(...args) { args.length ? super(...args) : super(1e12 + ++ticks * 997) } static now() { return 1e12 + ++ticks * 997 } }

  const dice = (seed) => { let a = seed >>> 0; return () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296 } }
  const off = (b, x, y) => Math.hypot(Math.max(b.x - x, 0, x - b.x - b.w), Math.max(b.y - y, 0, y - b.y - b.h))
  /** As the page's `demo` and `tall` (picture/ground.ts) stand: three cards with the question in the free place, or four with it under them. `report`: the places of words of one, which has no cards. */
  function places(w, h, scale, seed, report) {
    const wide = w > 1200, edge = wide ? 44 : 40, many = wide ? 3 : 4, gap = 30, cw = (w - 2 * edge - gap) / 2, ch = (h - edge - (wide ? 104 : 330) - gap) / 2, cards = []
    for (let i = 0; i < many; i++) cards.push({ x: edge + (i % 2) * (cw + gap), y: edge + Math.floor(i / 2) * (ch + gap), w: cw, h: ch, hue: ["#5179ea", "#ee8434", "#3fa65c", "#dc5db4"][i] })
    if (report) cards.length = 0
    const foot = (report ?? (wide ? [[44, h - 66, 122, 24], [1300, h - 62, 256, 20]] : [[40, h - 70, 166, 33], [811, h - 63, 349, 27]])).map(([x, y, w, h]) => ({ x, y, w, h }))
    const title = report ? foot[0] : wide ? { x: edge + cw + gap, y: h - 198, w: cw, h: 94 } : { x: edge, y: h - 306, w: w - 2 * edge, h: 130 }
    const words = [title, ...foot]
    return { w, h, scale, seed, random: dice(seed), title, foot, cards, away: (x, y) => Math.min(...words.map((b) => off(b, x, y))),
      near(x, y) { let best = { far: Infinity, card: 0 }; cards.forEach((b, i) => { const far = off(b, x, y); if (far < best.far) best = { far, card: i } }); return best } }
  }

  Object.assign(globalThis, { Path2D: Path2DStand, OffscreenCanvas: OffscreenCanvasStand, ImageData: ImageDataStand, Date: DateStand })
  try { performance.now = () => ++ticks * 997 } catch { /* then it stays */ }
  // the first two are the same but for the moment: they must ask for the same. All in one go: the page has loaded when they are over
  const RUNS = [[1600, 1000, 0.2, 7], [1600, 1000, 0.2, 7], [1600, 1000, 2, 7], [1200, 1400, 1, 11], [1600, 6000, 1, 12],
    [1600, 997, 1, 13, [[96, 67, 663, 296], [96, 359, 1235, 237], [96, 620, 1080, 247], [96, 921, 150, 36], [1034, 921, 470, 36]]],
    [1200, 2007, 1, 14, [[72, 341, 455, 52], [72, 431, 1056, 1222], [72, 1711, 1001, 135], [72, 1913, 186, 45], [545, 1913, 583, 45]]]]
  function run(make, i) {
    const [w, h, scale, seed, report] = RUNS[i], at = places(w, h, scale, seed, report), canvas = { width: Math.round(w * scale), height: Math.round(h * scale) }, { x, seen } = context(canvas, [scale, 0, 0, scale, 0, 0]), began = clock()
    const tell = (what) => say("basalt-touched " + JSON.stringify({ run: i, w, h, cards: at.cards.length, ms: Math.round(clock() - began), read, ...what }))
    Math.random = at.random
    read = false
    try {
      make()(x, at)
    } catch (e) {
      const line = /page\.html:(\d+)/.exec((e && e.stack) || "")
      tell({ error: (e instanceof Error || e && e.name ? `${e.name}: ${e.message}` : String(e)).slice(0, 600), line: line ? +line[1] : null })
      return false                                      // the others would say the same
    }
    const { paints, flat, words, corners, ink } = seen
    tell({ hash: ink.hash$(), paints, flat, words, corners })
    return true
  }
  // `only`: one of them, for a page that did not come to an end with all
  return (make, only) => { if (only !== undefined) run(make, only); else for (let i = 0; i < RUNS.length && run(make, i); i++); }
})()
