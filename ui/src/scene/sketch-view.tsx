import { useEffect, useRef } from "react"

import { useEngine } from "@/app/engine"
import { run, stop } from "@/components/motion/clock"
import { useMediaQuery } from "@/lib/useMediaQuery"
import { filled, heat, places, streams } from "./feed"
import { createSketch } from "./sketch"

/** The flat picture of the engine at work, at 30 frames a second at most. What it shows is written beside it. */
export function Sketch({ className }: { className?: string }) {
  const { frame } = useEngine(), box = useRef<HTMLCanvasElement>(null), sketch = useRef<ReturnType<typeof createSketch> | null>(null), tiers = useRef<number[]>([])
  const still = useMediaQuery("(prefers-reduced-motion: reduce)")
  useEffect(() => {
    const s = sketch.current = createSketch(box.current!), key = {}
    let last = 0
    if (!still) run(key, (t) => { if (t - last > 30) { last = t; s.draw(t) } return true })
    const themes = new MutationObserver(() => { s.theme(); if (still) s.draw(performance.now(), true) })
    themes.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] })
    return () => { stop(key); themes.disconnect(); sketch.current = null }
  }, [still])
  useEffect(() => {
    if (!frame) return
    const tier = tiers.current = places(frame.experts_map, tiers.current), asleep = frame.live.state === "asleep"
    sketch.current?.update({ tier, heat: heat(asleep ? [] : frame.experts_map?.recent, tier.length), streams: asleep ? [] : streams(frame), asleep, filled: filled(frame) })
    if (still) sketch.current?.draw(performance.now(), true)
  }, [frame, still])
  return <canvas ref={box} aria-hidden="true" className={className} />
}
