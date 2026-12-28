// A Mermaid diagram. Its colours are the page's own through CSS variables (chat.css), so a change of theme needs no new drawing.
import { useEffect, useLayoutEffect, useRef, useState } from "react"
import mermaid from "mermaid"
import { cn } from "cn"

// what a diagram may not set for itself: its look belongs to the page, and its style could load from elsewhere
mermaid.initialize({ startOnLoad: false, theme: "base", securityLevel: "strict", fontFamily: "Geist, ui-sans-serif, system-ui, sans-serif" })

const AWAY = "script, foreignObject, image, iframe, animate, set"
/** Its text is a stranger's: whatever could run or load goes before the drawing stands in the page. */
export function clean(svg: string): SVGSVGElement {
  const el = new DOMParser().parseFromString(svg, "text/html").querySelector("svg")
  if (!el) throw new Error("The diagram came out empty.")
  for (const bad of el.querySelectorAll(AWAY)) bad.remove()
  for (const s of el.querySelectorAll("style")) if (/@import|url\(\s*["']?(?!#)/i.test(s.textContent ?? "")) s.remove()
  for (const n of [el, ...el.querySelectorAll("*")])
    for (const a of [...n.attributes]) {
      if (/^on/i.test(a.name) || /url\(\s*["']?(?!#)/i.test(a.value)) n.removeAttribute(a.name)
      else if (/href$/i.test(a.name) && !/^#|^https?:/i.test(a.value)) n.removeAttribute(a.name)
    }
  for (const a of el.querySelectorAll("a")) { a.setAttribute("target", "_blank"); a.setAttribute("rel", "noopener noreferrer") }
  return el as unknown as SVGSVGElement
}

/** The drawing as a file: with the colours it has on the page, which it takes from there. */
export function standalone(svg: SVGSVGElement): string {
  const out = svg.cloneNode(true) as SVGSVGElement, css = getComputedStyle(svg), probe = document.createElement("canvas").getContext("2d", { willReadFrequently: true })!
  const flat = (v: string) => { probe.clearRect(0, 0, 1, 1); probe.fillStyle = "#888"; probe.fillStyle = v; probe.fillRect(0, 0, 1, 1); const [r, g, b] = probe.getImageData(0, 0, 1, 1).data; return `rgb(${r} ${g} ${b})` }
  for (const name of VARS) out.style.setProperty(name, flat(css.getPropertyValue(name)))
  const box = svg.viewBox.baseVal
  out.setAttribute("width", String(box.width))
  out.setAttribute("height", String(box.height))
  out.style.background = flat(getComputedStyle(document.documentElement).getPropertyValue("--surface"))
  return new XMLSerializer().serializeToString(out)
}
const VARS = ["primaryColor", "primaryTextColor", "primaryBorderColor", "secondaryColor", "tertiaryColor", "lineColor", "textColor", "mainBkg", "background", "noteBkgColor", "noteTextColor", "noteBorderColor", "edgeLabelBackground", "clusterBkg", "clusterBorder", "titleColor",
  ...[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12].map((n) => `pie${n}`), ...[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11].map((n) => `cScale${n}`)].map((n) => `--mermaid-${n}`)

let next = 1

/** Drag and wheel on the whole screen; in the reply the drawing only fits its width. */
function useZoom(on: boolean) {
  const area = useRef<HTMLDivElement>(null), [at, setAt] = useState({ x: 0, y: 0, k: 1 })
  if (!on && (at.k !== 1 || at.x || at.y)) setAt({ x: 0, y: 0, k: 1 })
  useEffect(() => {
    const el = area.current
    if (!on || !el) return
    const wheel = (e: WheelEvent) => {
      e.preventDefault()
      const r = el.getBoundingClientRect(), px = e.clientX - r.left - r.width / 2, py = e.clientY - r.top - r.height / 2
      setAt((a) => { const k = Math.min(12, Math.max(0.5, a.k * Math.exp(-e.deltaY / 400))), f = k / a.k; return { k, x: px - (px - a.x) * f, y: py - (py - a.y) * f } })
    }
    el.addEventListener("wheel", wheel, { passive: false })
    return () => el.removeEventListener("wheel", wheel)
  }, [on])
  return {
    area, style: on ? { transform: `translate(${at.x}px, ${at.y}px) scale(${at.k})` } : undefined,
    onPointerDown: (e: React.PointerEvent) => { if (on && !(e.target as Element).closest("a")) e.currentTarget.setPointerCapture(e.pointerId) },
    onPointerMove: (e: React.PointerEvent) => { if (on && e.currentTarget.hasPointerCapture(e.pointerId)) { const { movementX: x, movementY: y } = e; setAt((a) => ({ ...a, x: a.x + x, y: a.y + y })) } },
  }
}

export default function Diagram({ source, full, onFail }: { source: string; full: boolean; onFail(why: string): void }) {
  const seat = useRef<HTMLDivElement>(null), [done, setDone] = useState(false), { area, style, ...drag } = useZoom(full), fail = useRef(onFail)
  useLayoutEffect(() => { fail.current = onFail })
  useEffect(() => {
    let on = true
    const id = `mermaid-${next++}`
    mermaid.render(id, source).then(({ svg, width }) => {
      if (!on || !seat.current) return
      const el = clean(svg), room = seat.current.clientWidth
      // a wide one is not made so small that its words cannot be read: it scrolls
      if (width > room * 1.6) el.style.minWidth = `${Math.round(width / 1.6)}px`
      seat.current.replaceChildren(el)
      setDone(true)
    }).catch((e: Error) => { if (on) fail.current(e.message) })
    return () => { on = false }
  }, [source])
  return (
    <div ref={area} {...drag} className={cn("overflow-auto p-4", full && "grid flex-1 cursor-grab touch-none place-items-center overflow-hidden active:cursor-grabbing", !done && "min-h-40")}>
      <div ref={seat} style={style} className="md-diagram w-full" />
    </div>
  )
}
