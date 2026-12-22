import { useEffect, useRef, useState, type RefObject } from "react"

import type { Frame } from "@/app/engine"
import { useMediaQuery } from "@/lib/useMediaQuery"
import { heat, streams } from "./readings"
import { createScene, type Scene } from "./scene"

/**
 * The 3D picture, filling its positioned parent. `stage` is the area it should be centred in; elements marked `data-slot-start`
 * inside `root` are where the slots' streams begin. Without WebGL the page simply has no picture: every number is beside it.
 */
export function Core({ frame, live, root, stage }: { frame: Frame; live: boolean; root: RefObject<HTMLElement | null>; stage: RefObject<HTMLElement | null> }) {
  const box = useRef<HTMLDivElement>(null), scene = useRef<Scene | null>(null), [lost, setLost] = useState(0)
  const still = useMediaQuery("(prefers-reduced-motion: reduce)")

  useEffect(() => {
    // a canvas of its own each time: a released WebGL context cannot be used again
    const canvas = document.createElement("canvas")
    canvas.className = "absolute inset-0 size-full"
    box.current!.append(canvas)
    const layout = () => {
      const c = canvas.getBoundingClientRect(), s = (stage.current ?? canvas).getBoundingClientRect()
      const starts = [...(root.current?.querySelectorAll("[data-slot-start]") ?? [])].map((e) => e.getBoundingClientRect())
      const area = { x: s.left - c.left, y: s.top - c.top, w: s.width, h: s.height }
      return { stage: area, slots: Array.from({ length: Math.max(4, starts.length) }, (_, i) => {
        const r = starts[i]
        // rows above or below the picture (phones) start at its left edge instead
        return r && r.top < c.bottom && r.bottom > c.top ? { x: r.right - c.left, y: r.top + r.height / 2 - c.top } : { x: area.x, y: area.y + area.h * (0.2 + 0.2 * i) }
      }) }
    }
    const s = createScene(canvas, layout, still)
    scene.current = s
    const onLost = (e: Event) => { e.preventDefault(); setLost((n) => n + 1) }
    canvas.addEventListener("webglcontextlost", onLost)
    const themes = new MutationObserver(() => s?.theme())
    themes.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] })
    return () => { canvas.removeEventListener("webglcontextlost", onLost); themes.disconnect(); s?.destroy(); scene.current = null; canvas.remove() }
  }, [root, stage, still, lost])

  const map = frame.experts_map
  useEffect(() => {
    const tier = map?.tier ?? []
    scene.current?.update({ tier, heat: heat(map?.recent, tier.length), streams: streams(frame), live })
  }, [frame, live, map, still, lost])

  return <div ref={box} aria-hidden="true" className="absolute inset-0 overflow-hidden" />
}
