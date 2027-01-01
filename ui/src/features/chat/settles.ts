// When is a page with a large canvas ready for its picture? It is looked at, not timed. Like `still`, these functions run inside the shut frame by their source text: they may use nothing from outside themselves.

/** What is on a canvas of `w` times `h` pixels. `marks`: so many of them stand out from their neighbours, which neither one colour nor a soft gradient does; `strength`: how much all of them do, 0 to 1. */
export function marksOf(d: ArrayLike<number>, w: number, h: number): { marks: number; strength: number } {
  let marks = 0, all = 0
  for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) {
    let most = 0
    for (let k = 0; k < 3; k++) { const i = (y * w + x) * 4 + k, v = 2 * d[i]; most = Math.max(most, Math.abs(v - d[i - 4] - d[i + 4]), Math.abs(v - d[i - 4 * w] - d[i + 4 * w])) }
    if (most > 6) marks++
    all += Math.min(1, most / 64)
  }
  return { marks, strength: all / ((w - 2) * (h - 2)) }
}
/** Whether a page has no canvas of its own, but a script that makes one. */
export const makesCanvas = (source: string): boolean => !/<canvas\b/i.test(source) && /\bWebGLRenderer\b|createElement\(\s*["'`]canvas/.test(source)
/** Of 160 times 100 pixels fewer than so many stand out: the canvas is empty. */
export const EMPTY = 12

export interface Settled { /** The time was over, and it was empty, covered or still growing. */ unready: boolean; /** The best look at a canvas, for one that has less on it now. */ instead: Map<Element, HTMLCanvasElement> }
/**
 * Looks at the large canvases every 200 ms until something is drawn and has stopped to grow for some looks, longer where it grows in steps, and for some frames, as a busy browser gives few. Movement is no growth. What fades in grows; a loading word or a layer
 * over the canvas is not ready, but one with something to press is how the page begins. Null, at once, when there is no large canvas; `makes`: a script of it makes one, which may take a moment. After `least` ms it says each time that it still waits, and after `most` it takes what there is.
 */
export async function settles(marks: typeof marksOf, empty: number, frame: (f: () => void) => void, least: number, most: number, makes: boolean, says: (what: "looks" | "waits") => void): Promise<Settled | null> {
  const W = 160, H = 100, rest = (t: number) => new Promise((r) => setTimeout(r, t)), began = performance.now(), passed = () => performance.now() - began
  const shows = (el: Element) => { let o = 1; for (let e: Element | null = el; e; e = e.parentElement) { const s = getComputedStyle(e); if (s.display === "none" || (e === el && s.visibility !== "visible")) return -1; o *= Number(s.opacity) } return o }
  const clip = (r: DOMRect) => { const x = Math.max(0, r.left), y = Math.max(0, r.top); return { x, y, w: Math.min(innerWidth, r.right) - x, h: Math.min(innerHeight, r.bottom) - y } }
  const large = () => [...document.querySelectorAll("canvas")].map((c) => { const r = c.getBoundingClientRect(), v = clip(r); return { c, r, v, area: v.w > 0 && v.h > 0 ? v.w * v.h : 0 } }).filter((q) => q.area > 0.15 * innerWidth * innerHeight && shows(q.c) >= 0).sort((a, b) => b.area - a.area).slice(0, 4)
  while (makes && !document.querySelector("canvas") && passed() < 2000) await rest(200)
  if (!large().length) return null
  says("looks")
  const see = document.createElement("canvas"), instead = new Map<Element, HTMLCanvasElement>()
  see.width = W; see.height = H
  const g = see.getContext("2d", { willReadFrequently: true })!
  /** All of them as they lie over each other, in the place of the largest. */
  const look = (all: ReturnType<typeof large>) => {
    const { v } = all[0], order = all.slice().sort((a, b) => (a.c.compareDocumentPosition(b.c) & 4 ? -1 : 1))
    g.globalAlpha = 1; g.fillStyle = "#808080"; g.fillRect(0, 0, W, H); g.imageSmoothingQuality = "medium"
    for (const { c, r } of order) { g.globalAlpha = Math.max(0, Math.min(1, shows(c))); if (c.width && c.height) try { g.drawImage(c, ((r.left - v.x) * W) / v.w, ((r.top - v.y) * H) / v.h, (r.width * W) / v.w, (r.height * H) / v.h) } catch { /* nobody may read it */ } }
    try { return marks(g.getImageData(0, 0, W, H).data, W, H) } catch { return { marks: W * H, strength: 1 } }
  }
  const PRESS = "button,a[href],input,select,[role=button]", WORD = /^\W*(?:loading|please wait|preparing|generating|building|initiali[sz]ing|đang (?:tải|dựng|khởi))(?![a-z])|\bloading\s*(?:…|\.{2,}|\d+ ?%)/i
  const hidden = ({ c, v }: ReturnType<typeof large>[number]) => {
    for (const el of [...document.body.querySelectorAll<HTMLElement>("*")].slice(0, 2000)) {
      if (el === c || el.contains(c) || /^(?:script|style|canvas)$/i.test(el.tagName)) continue
      if (!el.childElementCount && el.textContent!.length < 60 && WORD.test(el.textContent!.trim()) && el.getClientRects().length && shows(el) > 0.1) return true
      const r = clip(el.getBoundingClientRect())
      if (!(Math.min(r.x + r.w, v.x + v.w) - Math.max(r.x, v.x) > 0.75 * v.w && Math.min(r.y + r.h, v.y + v.h) - Math.max(r.y, v.y) > 0.75 * v.h)) continue
      const [, , , alpha = "1"] = getComputedStyle(el).backgroundColor.match(/[\d.]+/g) ?? []
      if (Number(alpha) * shows(el) < 0.5 || el.querySelector(PRESS) || el.matches(PRESS)) continue
      // above or below it: asked of the browser, to which one that takes no presses is not there
      const both = [el, c], had = both.map((e) => e.getAttribute("style"))
      for (const e of both) e.style.setProperty("pointer-events", "auto", "important")
      const at = document.elementsFromPoint(v.x + v.w / 2, v.y + v.h / 2), over = at.includes(el) && at.indexOf(el) < at.indexOf(c)
      both.forEach((e, i) => { if (had[i] === null) e.removeAttribute("style"); else e.setAttribute("style", had[i]) })
      if (over) return true
    }
    return false
  }
  let best = 0, now = 0, steady = 0, n = 0, from = 0, grew = 0, gap = 0, over = false
  frame(function f() { n++; if (!over) frame(f) })
  try {
    for (;;) {
      const all = large()
      if (!all.length) return { unready: false, instead }
      const seen = look(all), t = passed(), out = seen.marks < empty || hidden(all[0])
      now = out ? 0 : seen.strength
      if (now > best * 1.08 + 0.002) {
        if (best) gap = Math.max(gap, t - grew)
        best = now; grew = t; steady = 0; from = n
        // only one that is not ready in time can need it: not before it has grown once
        if (gap) for (const { c } of all) try { const k = document.createElement("canvas"); k.width = c.width; k.height = c.height; k.getContext("2d")!.drawImage(c, 0, 0); instead.set(c, k) } catch { /* too large */ }
      } else if (out) { steady = 0; from = n } else steady++
      if ((steady >= 5 || (steady > 1 && t - grew > 2500)) && n - from >= 3 && t - grew > gap * 1.5) return { unready: false, instead: new Map() }
      if (t > most) return { unready: true, instead: now < best * 0.7 ? instead : new Map() }
      if (t > least) says("waits")
      await rest(200)
    }
  } finally { over = true }
}

/**
 * Safari says that an image is there, and draws it, when the pictures inside it are not, and again so for each size it is drawn in: the picture of a page then had no canvas. So what was drawn is compared with the same drawing without them, and is drawn again until each
 * place differs. One that is covered or has nothing on it never does, and is waited for only so long. `c`: as it is drawn, all of it `w` times `h` of the page; `places`: in the page.
 */
export async function arrives(doc: string, c: HTMLCanvasElement, draw: (i: HTMLImageElement) => void, img: HTMLImageElement, w: number, h: number, places: { x: number; y: number; w: number; h: number }[], most = 1500): Promise<void> {
  const k = Math.min(1, 160 / w), W = Math.max(1, Math.round(w * k)), H = Math.max(1, Math.min(4000, Math.round(h * k))), small = document.createElement("canvas"), began = performance.now(), without = new Image()
  small.width = W; small.height = H
  const g = small.getContext("2d", { willReadFrequently: true })!, drawn = (i: HTMLImageElement) => { c.getContext("2d")!.clearRect(0, 0, c.width, c.height); draw(i); g.clearRect(0, 0, W, H); g.drawImage(c, 0, 0, W, H); return g.getImageData(0, 0, W, H).data }
  without.src = "data:image/svg+xml;charset=utf-8," + encodeURIComponent(doc.replace(/ src="data:image[^"]*"/g, ' src="data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7"'))
  await without.decode()
  const bare = drawn(without).slice()
  let left = places.filter((p) => p.w * k >= 2 && p.h * k >= 2 && p.y * k < H - 1 && p.x < w)
  for (;;) {
    const d = drawn(img)
    left = left.filter((p) => {
      for (let y = Math.max(0, Math.ceil(p.y * k)); y < Math.min(H, (p.y + p.h) * k - 1); y++) for (let x = Math.max(0, Math.ceil(p.x * k)); x < Math.min(W, (p.x + p.w) * k - 1); x++) { const i = (y * W + x) * 4; for (let n = 0; n < 4; n++) if (Math.abs(d[i + n] - bare[i + n]) > 6) return false }
      return true
    })
    if (!left.length || performance.now() - began > most) return
    await new Promise((r) => setTimeout(r, 40))
  }
}
