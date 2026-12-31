// Letters on a canvas, for the shared pictures: which font, where a line ends, what is cut. No React.
const LATIN = /^[\u0000-\u017f\u2010-\u2026\u20ac\u2122\u2190-\u2193\u2212]*$/
/** Our letters have no Vietnamese tones; a word whose letters come from two fonts looks broken, so such a text has one other font for all of it. */
export const sans = (t: string) => (LATIN.test(t) ? "Geist, sans-serif" : '"Helvetica Neue", Helvetica, "Segoe UI", Arial, sans-serif')
export type Pen = CanvasRenderingContext2D
export const font = (x: Pen, t: string, size: number, weight: number, tight = 0) => { x.font = `${weight} ${size}px ${sans(t)}`; x.letterSpacing = `${size * tight}px` }

/** The lines of a text at a width, in the letters that `font` set. */
export function wrap(x: Pen, text: string, width: number): string[] {
  const out: string[] = []
  for (const part of text.split("\n")) {
    let line = ""
    for (let word of part.split(/\s+/).filter(Boolean)) {
      const next = line ? `${line} ${word}` : word
      if (x.measureText(next).width <= width) { line = next; continue }
      if (line) out.push(line)
      // an address or a line of code that is wider than all of it
      while (x.measureText(word).width > width && word.length > 1) { let n = word.length - 1; while (n > 1 && x.measureText(word.slice(0, n)).width > width) n--; out.push(word.slice(0, n)); word = word.slice(n) }
      line = word
    }
    if (line) out.push(line)
  }
  return out
}
export function short(x: Pen, text: string, width: number): string {
  if (x.measureText(text).width <= width) return text
  let t = text
  while (t && x.measureText(`${t}…`).width > width) t = t.slice(0, -1)
  return `${t.trimEnd()}…`
}
