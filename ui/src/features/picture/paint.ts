// A ground by its id, ours or one that a model wrote, with the colours of all that stands on it, and calm enough for the words. No React.
import { atOf, bright, brightOf, contrast, light, type Spec } from "./ground"
import { GROUNDS } from "./grounds"
import { own } from "./own"
import { paintCode, paintOwn } from "./run"
import { styleOf, type Style } from "./style"
import { smooth } from "./grounds/tools"

/** What small letters need, and so much of a place may miss it; and so many steps of lightness may lie between its parts, for words are not read well across a pattern. */
const ENOUGH = 4.5, STRAY = 0.02, LIVELY = 11
/** Makes sure that the quiet letters are read well at every place of words: where they are not, one soft veil in the ground's own tone lies over all of them, as thin as will do, and fades out from there. `tone`: what lies under the words then; `a`: how dense the veil is. */
export function calmed(x: CanvasRenderingContext2D, spec: Spec, style: Style): { tone: string; a: number } {
  const at = atOf(spec), k = spec.scale, ink = brightOf(style.quiet), dark = style.theme === "dark", places = spec.title ? [spec.title, ...spec.foot] : spec.foot
  const read = places.map((b) => {
    const s = Math.min(k, 0.5), w = Math.max(1, Math.round(b.w * s)), h = Math.max(1, Math.round(b.h * s)), y = new OffscreenCanvas(w, h).getContext("2d", { willReadFrequently: true })!
    y.drawImage(x.canvas, b.x * k, b.y * k, b.w * k, b.h * k, 0, 0, w, h)
    return y.getImageData(0, 0, w, h).data
  })
  const poor = (tone: number[], a: number) => read.some((d) => {
    const v = new Float32Array(d.length / 4)
    for (let i = 0, k = 0; k < v.length; i += 4, k++) v[k] = bright(d[i] + (tone[0] - d[i]) * a, d[i + 1] + (tone[1] - d[i + 1]) * a, d[i + 2] + (tone[2] - d[i + 2]) * a)
    v.sort()
    const low = v[Math.floor(v.length * STRAY)], high = v[Math.ceil(v.length * (1 - STRAY)) - 1]
    return contrast(dark ? high : low, ink) < ENOUGH || light(high) - light(low) > LIVELY
  })
  const middle = [0, 1, 2].map((q) => { const v = Uint8Array.from(read.flatMap((d) => Array.from(d.filter((_, i) => i % 4 === q)))).sort(); return v[v.length >> 1] ?? 0 })
  let tone = middle, a = 0
  if (poor(tone, 0)) {
    // darker or lighter until letters stand out from it
    while (contrast(bright(tone[0], tone[1], tone[2]), ink) < ENOUGH + 1 && tone.some((v) => (dark ? v > 1 : v < 254))) tone = tone.map((v) => (dark ? v * 0.94 : v + (255 - v) * 0.06))
    for (a = 0.2; a < 1 && poor(tone, a);) a = Math.min(1, a + 0.1)
    // between cards it has to be short, on a free ground nobody should see where it ends
    const far = spec.cards.length ? 90 : 300, w = Math.ceil(spec.w / 5), h = Math.ceil(spec.h / 5), c = new OffscreenCanvas(w, h), y = c.getContext("2d")!, d = y.createImageData(w, h)
    for (let r = 0, i = 0; r < h; r++) for (let q = 0; q < w; q++, i += 4) { for (let j = 0; j < 3; j++) d.data[i + j] = tone[j]; d.data[i + 3] = 255 * a * (1 - smooth(8, far, at.away(((q + 0.5) / w) * spec.w, ((r + 0.5) / h) * spec.h))) }
    y.putImageData(d, 0, 0); x.imageSmoothingQuality = "high"; x.drawImage(c, 0, 0, spec.w, spec.h)
  }
  return { tone: `#${middle.map((v, q) => Math.round(v + (tone[q] - v) * a).toString(16).padStart(2, "0")).join("")}`, a }
}

/** `ground`: "ember", or "own." with the id of one that a model wrote. `tone`: the colour under the words. */
export async function paint(ground: string, spec: Spec, signal: AbortSignal): Promise<{ picture: HTMLCanvasElement; style: Style; tone: string }> {
  const house = GROUNDS.find((g) => g.id === ground)
  const painted = house ? await paintOwn(house.id, spec, signal) : await paintCode((await own.whole(ground.slice(4))).code ?? "", spec, signal)
  const style = styleOf(painted.dark, house?.slab, painted.accent ?? house?.accent), picture = document.createElement("canvas"), x = picture.getContext("2d")!
  picture.width = painted.picture.width; picture.height = painted.picture.height
  x.drawImage(painted.picture, 0, 0); painted.picture.close(); x.scale(spec.scale, spec.scale)
  return { picture, style, tone: calmed(x, spec, style).tone }
}
