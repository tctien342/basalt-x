/**
 * The contour terrain, one copy for the Share card and the locked screen
 * (port of serve/web/share.js's terrain half): a fresh noise field with an
 * elongated ridge, contour lines (grey, then ember on the high ones) faded by
 * `opt.fade(x, y, hot)` in 0..1, a base fill and a balanced grain. `c` is the
 * canvas, W x H the layout size (the backing store is W*dpr), `opt.ridge` =
 * [cx0, cxSpan, cy0, cySpan] in 0..1 of the canvas.
 */

export function mulberry(a: number): () => number {
  return function () {
    a |= 0
    a = (a + 0x6d2b79f5) | 0
    let x = Math.imul(a ^ (a >>> 15), 1 | a)
    x = (x + Math.imul(x ^ (x >>> 7), 61 | x)) ^ x
    return ((x ^ (x >>> 14)) >>> 0) / 4294967296
  }
}

function makeNoise(seed: number): (x: number, y: number) => number {
  const r = mulberry(seed)
  const P: number[] = []
  for (let i = 0; i < 256 * 256; i++) P.push(r())
  const g = (x: number, y: number) => P[((y & 255) << 8) | (x & 255)]
  const sm = (t: number) => t * t * (3 - 2 * t)
  const v = (x: number, y: number): number => {
    const xi = Math.floor(x)
    const yi = Math.floor(y)
    const fx = sm(x - xi)
    const fy = sm(y - yi)
    return (
      (g(xi, yi) * (1 - fx) + g(xi + 1, yi) * fx) * (1 - fy) +
      (g(xi, yi + 1) * (1 - fx) + g(xi + 1, yi + 1) * fx) * fy
    )
  }
  return (x, y) => {
    let acc = 0
    let amp = 0.5
    let f = 1
    for (let o = 0; o < 5; o++) {
      acc += amp * v(x * f, y * f)
      f *= 2
      amp *= 0.5
    }
    return acc / 0.97
  }
}

/** 0..1: deep ember → ember → hot yellow. */
const ramp = (t: number): [number, number, number] => {
  const st: [number, [number, number, number]][] = [
    [0, [184, 64, 26]],
    [0.5, [242, 102, 43]],
    [1, [255, 181, 71]],
  ]
  for (let i = 1; i < st.length; i++) {
    if (t <= st[i][0]) {
      const a = st[i - 1]
      const b = st[i]
      const u = (t - a[0]) / (b[0] - a[0])
      return a[1].map((c, k) => Math.round(c + (b[1][k] - c) * u)) as [number, number, number]
    }
  }
  return st[2][1]
}

/** Marching-squares segment tables for the contour lines (vanilla ST). */
const ST: ([number, number][] | null)[] = [
  null, [[3, 2]], [[2, 1]], [[3, 1]], [[0, 1]], [[3, 0], [2, 1]], [[0, 2]], [[3, 0]], [[3, 0]],
  [[0, 2]], [[0, 1], [3, 2]], [[0, 1]], [[3, 1]], [[2, 1]], [[3, 2]], null,
]

export interface TerrainOptions {
  ridge: [number, number, number, number]
  fade: (x: number, y: number, hot: boolean) => number
}

export function drawTerrain(
  c: HTMLCanvasElement,
  W: number,
  H: number,
  dpr: number,
  opt: TerrainOptions,
): void {
  c.width = W * dpr
  c.height = H * dpr
  const x = c.getContext("2d")
  if (!x) return
  x.scale(dpr, dpr)
  x.fillStyle = "#090B0D"
  x.fillRect(0, 0, W, H)
  // a new terrain each time: the noise and the ridge's place and angle
  const sd = (Math.random() * 4294967296) >>> 0
  const rr = mulberry(sd ^ 0x9e3779b9)
  const [c0, cs, y0, ys] = opt.ridge
  const cx = c0 + cs * rr()
  const cy = y0 + ys * rr()
  const an = (rr() - 0.5) * 0.6
  const ca = Math.cos(0.64 + an)
  const sa = Math.sin(0.64 + an)
  const nz = makeNoise(sd)
  const CS = 6
  const gw = Math.ceil(W / CS) + 2
  const gh = Math.ceil(H / CS) + 2
  const F = new Float32Array(gw * gh)
  const asp = W / H / 1.9
  for (let j = 0; j < gh; j++) {
    for (let i = 0; i < gw; i++) {
      const px = (i * CS) / W
      const py = (j * CS) / H
      const wx = (nz(px * 2.1 * asp + 9, py * 2.1) - 0.5) * 0.5
      const wy = (nz(px * 2.1 * asp, py * 2.1 + 17) - 0.5) * 0.5
      let h = nz((px * asp + wx) * 3.4, (py + wy) * 3.4 * 0.6) * 0.62
      const dx = (px - cx) * asp
      const dy = (py - cy) * 1.35
      const rot = dx * ca + dy * sa
      const ort = -dx * sa + dy * ca
      h += 0.5 * Math.exp(-((rot * rot) / 0.09 + (ort * ort) / 0.022))
      h += 0.22 * px
      F[j * gw + i] = h
    }
  }
  let mn = 1e9
  let mx = -1e9
  for (const v of F) {
    if (v < mn) mn = v
    if (v > mx) mx = v
  }
  const NL = 34
  x.lineCap = "round"
  for (let L = 0; L < NL; L++) {
    const lv = mn + (mx - mn) * (0.06 + (0.9 * L) / (NL - 1))
    const tr = L / (NL - 1)
    const hot = tr >= 0.66
    const segs: ([[number, number], [number, number]])[] = []
    for (let j = 0; j < gh - 1; j++) {
      for (let i = 0; i < gw - 1; i++) {
        const a = F[j * gw + i]
        const b = F[j * gw + i + 1]
        const cc = F[(j + 1) * gw + i + 1]
        const dd = F[(j + 1) * gw + i]
        const k = (a > lv ? 8 : 0) | (b > lv ? 4 : 0) | (cc > lv ? 2 : 0) | (dd > lv ? 1 : 0)
        const s = ST[k]
        if (!s) continue
        const P = (e: number): [number, number] => {
          const X = i * CS
          const Y = j * CS
          if (e === 0) return [X + (CS * (lv - a)) / (b - a), Y]
          if (e === 1) return [X + CS, Y + (CS * (lv - b)) / (cc - b)]
          if (e === 2) return [X + (CS * (lv - dd)) / (cc - dd), Y + CS]
          return [X, Y + (CS * (lv - a)) / (dd - a)]
        }
        for (const [e1, e2] of s) segs.push([P(e1), P(e2)])
      }
    }
    for (const [p, q] of segs) {
      const fade = opt.fade(p[0], p[1], hot)
      x.beginPath()
      x.moveTo(p[0], p[1])
      x.lineTo(q[0], q[1])
      if (hot) {
        const u = (tr - 0.66) / 0.34
        const [r, g, b] = ramp(u)
        x.strokeStyle = `rgba(${r},${g},${b},${(0.55 + 0.4 * u) * fade})`
        x.lineWidth = 1.7
      } else {
        const g = Math.round(70 + 60 * tr)
        x.strokeStyle = `rgba(${g - 8},${g + 4},${g + 16},${(0.28 + 0.35 * tr) * fade})`
        x.lineWidth = 1.1
      }
      x.stroke()
    }
  }
  // fine grain: each pixel black or white with equal chance, so it adds
  // texture without lifting the base
  const gc = document.createElement("canvas")
  gc.width = W
  gc.height = H
  const gx = gc.getContext("2d")
  if (gx) {
    const im = gx.createImageData(W, H)
    const r = mulberry(7)
    for (let i = 0; i < W * H; i++) {
      const v = r() < 0.5 ? 0 : 255
      im.data[i * 4] = v
      im.data[i * 4 + 1] = v
      im.data[i * 4 + 2] = v
      im.data[i * 4 + 3] = 9
    }
    gx.putImageData(im, 0, 0)
    x.drawImage(gc, 0, 0, W, H)
  }
}

export const smooth = (a: number, b: number, tt: number): number => {
  const t = Math.min(1, Math.max(0, (tt - a) / (b - a)))
  return t * t * (3 - 2 * t)
}

/** The Share card's terrain: the ridge kept in the right half, clear of the text; the grey lines fade toward the left. */
export const cardTerrain = (c: HTMLCanvasElement): void =>
  drawTerrain(c, 1200, 630, 1, {
    ridge: [0.79, 0.09, 0.38, 0.24],
    fade: (px, _py, hot) => (hot ? 1 : 0.22 + 0.78 * smooth(380, 820, px)),
  })

/**
 * The locked screen's backdrop, full size: the ridge toward the lower right,
 * lines quiet toward the middle and at half strength.
 */
export function lockTerrain(c: HTMLCanvasElement): void {
  // happy-dom and a not-yet-laid-out overlay report 0; fall back so the draw is safe
  const W = c.clientWidth || 640
  const H = c.clientHeight || 360
  drawTerrain(c, W, H, 2, {
    ridge: [0.82, 0.08, 0.7, 0.14],
    fade: (px, py) =>
      (0.15 + 0.85 * smooth(0.55, 1.25, Math.hypot((px - W / 2) / (W * 0.3), (py - H * 0.46) / (H * 0.3)))) * 0.5,
  })
}