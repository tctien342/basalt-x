import { useEffect, useRef } from "react"

import { useEngine } from "@/app/engine"
import { PACE, paced } from "@/components/motion/clock"
import { useMediaQuery } from "@/lib/useMediaQuery"
import { places, sceneData } from "./feed"
import { useShow } from "./show"
import { createSketch } from "./sketch"

/** The flat picture of the engine at work: the same data as the 3D one, at 30 frames a second at most. What it shows is written beside it. */
export function Sketch({ className }: { className?: string }) {
  const { frame, live } = useEngine(), show = useShow(), box = useRef<HTMLCanvasElement>(null), sketch = useRef<ReturnType<typeof createSketch> | null>(null), tiers = useRef<number[]>([])
  const still = useMediaQuery("(prefers-reduced-motion: reduce)")
  useEffect(() => {
    const s = sketch.current = createSketch(box.current!, still)
    // only while it can be seen, and at half the frames while nothing goes on
    let end: (() => void) | null = null
    const look = new IntersectionObserver((list) => { const seen = list.at(-1)!.isIntersecting; if (!seen) { end?.(); end = null } else if (!still) end ??= paced(() => (s.busy ? PACE.work : PACE.rest), (t) => s.draw(t)) })
    look.observe(box.current!)
    const themes = new MutationObserver(() => { s.theme(); if (still) s.draw(performance.now()) })
    themes.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] })
    return () => { end?.(); look.disconnect(); themes.disconnect(); sketch.current = null }
  }, [still])
  useEffect(() => {
    if (!frame) return
    // the names of a pack are not asked for one by one here: how many are learnt is in the overview
    tiers.current = places(frame.experts_map, tiers.current)
    sketch.current?.update(sceneData(frame, show, undefined, live, tiers.current))
    if (still) sketch.current?.draw(performance.now())
  }, [frame, show, live, still])
  return <canvas ref={box} aria-hidden="true" className={className} />
}
