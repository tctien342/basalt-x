/** The 1200 x 630 picture to share: the last benchmark, or the best speeds since the engine started. */
import { fixed } from "@/lib/format"
import { atOnce, FIXTURES, ORDER, type Result } from "./bench"

export interface CardData {
  title: string
  model: string
  gpu: string
  cpu: string
  build: string
  at: number
  figures: { label: string; value: string; reading: boolean }[]
}

export const benchCard = (r: Result): CardData => ({
  title: atOnce(r) > 1 ? `Benchmark, ${atOnce(r)} at once` : "Benchmark", model: r.model, gpu: r.gpu, cpu: r.cpu, build: r.build, at: r.at * 1000,
  figures: ORDER.map((id) => ({ label: FIXTURES[id].label, value: fixed(r.rows[id].tps, id === "prefill" ? 0 : 1), reading: id === "prefill" })),
})

export const cardFile = (d: CardData) => `basalt-${`${d.title} ${d.model}`.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "")}.png`

const W = 1200, H = 630, L = 72
const SANS = "Geist, sans-serif", MONO = '"Geist Mono", monospace'

export function drawCard(canvas: HTMLCanvasElement, d: CardData): void {
  const x = canvas.getContext("2d")
  if (!x) return
  // the theme's own colours, so the picture looks like the page it came from
  const css = getComputedStyle(document.documentElement), c = (name: string) => css.getPropertyValue(`--${name}`).trim()
  canvas.width = W; canvas.height = H
  const text = (s: string, at: number, y: number, size: number, color: string, weight = 400, family = SANS, max = W - 2 * L) => {
    for (;;) { x.font = `${weight} ${size}px ${family}`; if (size <= 12 || x.measureText(s).width <= max) break; size -= 1 }
    x.fillStyle = c(color); x.fillText(s, at, y)
    return x.measureText(s).width
  }
  const rule = (y: number) => { x.fillStyle = c("line"); x.fillRect(L, y, W - 2 * L, 2) }

  x.fillStyle = c("bg"); x.fillRect(0, 0, W, H)
  x.textBaseline = "alphabetic"
  mark(x, L, 58, 2, c("ember"), c("fg"))
  text("Basalt-X", L + 62, 94, 34, "fg", 600)
  x.textAlign = "right"
  text(`${d.title}, ${new Date(d.at).toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric" })}`, W - L, 92, 24, "fg-3")
  x.textAlign = "left"
  text(d.model, L, 214, 60, "fg", 600)
  text([d.gpu, d.cpu].filter(Boolean).join("  ·  "), L, 262, 26, "fg-2")
  rule(320)

  const width = (W - 2 * L) / d.figures.length
  d.figures.forEach((f, i) => {
    const at = L + i * width
    x.fillStyle = c(f.reading ? "read" : "ember"); x.fillRect(at, 368, 14, 14)
    text(f.label, at + 24, 382, 22, "fg-2", 400, SANS, width - 40)
    text(f.value, at, 468, 76, "fg", 600, SANS, width - 24)
    text("tok/s", at, 508, 22, "fg-3")
  })

  rule(546)
  text(d.build, L, 590, 18, "fg-3", 400, MONO, 700)
  x.textAlign = "right"
  text("basaltllm.com", W - L, 590, 18, "fg-3", 400, MONO)
  x.textAlign = "left"
}

/** The sidebar's mark (basalt columns from above), `scale` times its 24 px size. */
function mark(x: CanvasRenderingContext2D, left: number, top: number, scale: number, ember: string, fg: string) {
  x.save()
  x.translate(left, top); x.scale(scale, scale)
  for (const [path, color, alpha] of [
    ["M12 1.8 16.4 4.3v5L12 11.8 7.6 9.3v-5Z", ember, 1],
    ["M7 10.4l4.4 2.5v5L7 20.4l-4.4-2.5v-5Z", fg, 0.85],
    ["M17 10.4l4.4 2.5v5L17 20.4l-4.4-2.5v-5Z", fg, 0.45],
  ] as const) { x.globalAlpha = alpha; x.fillStyle = color; x.fill(new Path2D(path)) }
  x.restore()
}
