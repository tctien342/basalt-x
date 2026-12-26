import { useEffect, useLayoutEffect, useRef, useState } from "react"
import { useLocation } from "react-router"

import { useEngine } from "@/app/engine"
import { useJob } from "@/features/train/bits"
import { useMediaQuery } from "@/lib/useMediaQuery"
import { copies, filled, heat, indexed, places, rests, streams, tableRows, training } from "./feed"
import { createScene, type Scene } from "./scene"
import { useShow } from "./show"

/**
 * The 3D picture behind the whole app. A page that marks a `data-stage` area gets it there in full (`calm`: at half the frames; `off`: no picture as long as it is there, as on the Chat page, which has the flat one of `sketch.ts`); behind the
 * other pages it is dim. Without WebGL there is simply no picture.
 */
export function Backdrop() {
  const { frame, live } = useEngine(), { pathname } = useLocation(), show = useShow()
  // the names of a pack, one by one, only where they can be seen
  const trainer = useJob(show?.job.pack && pathname === "/" ? show.job.id : null).data?.trainer
  const box = useRef<HTMLDivElement>(null), scene = useRef<Scene | null>(null), tiers = useRef<number[]>([]), [lost, setLost] = useState(0), [up, setUp] = useState(0)
  const inset = useRef({ left: 320, top: 138, right: 352, bottom: 240 })   // the Overview's, until it was measured
  const still = useMediaQuery("(prefers-reduced-motion: reduce)")

  useEffect(() => {
    // a canvas of its own each time: a released WebGL context cannot be used again
    const canvas = document.createElement("canvas")
    canvas.className = "absolute inset-0 size-full"
    box.current!.append(canvas)
    const measure = () => {
      const c = canvas.getBoundingClientRect(), stage = document.querySelector<HTMLElement>("[data-stage]:not([data-stage=off])"), mark = stage?.getBoundingClientRect()
      // noted here and not asked with :has() in the style, which the browser would check again for every word a reply gets
      const show = document.querySelector("[data-stage=off]") ? "off" : mark ? "full" : "dim"
      box.current!.dataset.show = show
      const m = (document.getElementById("main") ?? canvas).getBoundingClientRect(), wide = innerWidth >= 1024
      if (mark && wide) inset.current = { left: mark.left - m.left, top: mark.top - m.top, right: m.right - mark.right, bottom: m.bottom - mark.bottom }
      // on the other pages it stays where the Overview has it
      const i = wide ? inset.current : { left: 0, top: 310, right: 0, bottom: m.height - 598 }
      const s = mark ?? { left: m.left + i.left, top: m.top + i.top, width: m.width - i.left - i.right, height: m.height - i.top - i.bottom }
      return { x: s.left - c.left, y: s.top - c.top, w: Math.max(200, s.width), h: Math.max(200, s.height), calm: stage?.dataset.stage === "calm", dim: !stage, off: show === "off", snap: !wide }
    }
    // six times a second are enough where the picture glides to its place; on a phone it is tied to the page that scrolls
    let place = measure(), next = 0
    const layout = () => {
      const now = performance.now()
      if (place.snap || now > next) { place = measure(); next = now + 160 }
      return place
    }
    // the page's own content comes first
    let s: Scene | null = null
    const start = () => { s = scene.current = createScene(canvas, layout, still); setUp((n) => n + 1) }
    const idle = "requestIdleCallback" in window ? requestIdleCallback(start, { timeout: 1000 }) : 0, timer = idle ? 0 : setTimeout(start, 100)
    const onLost = (e: Event) => { e.preventDefault(); setLost((n) => n + 1) }
    canvas.addEventListener("webglcontextlost", onLost)
    const themes = new MutationObserver(() => s?.theme())
    themes.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] })
    return () => { if (idle) cancelIdleCallback(idle); clearTimeout(timer); canvas.removeEventListener("webglcontextlost", onLost); themes.disconnect(); s?.destroy(); scene.current = null; canvas.remove() }
  }, [still, lost])

  // the page that opens is drawn before the picture goes on
  const page = pathname.split("/")[1]
  useLayoutEffect(() => scene.current?.yield(), [page])

  useEffect(() => {
    if (!frame) return
    const tier = tiers.current = places(frame.experts_map, tiers.current)
    const asleep = rests(show) || frame.live.state === "asleep"
    scene.current?.update({ tier, heat: heat(asleep ? [] : frame.experts_map?.recent, tier.length), streams: asleep ? [] : streams(frame), live, training: training(show, trainer), asleep, filled: filled(frame), waking: frame.live.state === "loading" && frame.live.load?.kind === "wake", table: tableRows(frame), copies: copies(frame, tier), index: indexed(frame) })
  }, [frame, show, trainer, live, still, lost, up])

  return <div ref={box} aria-hidden="true" className="pointer-events-none absolute inset-0 -z-10 overflow-hidden opacity-20 transition-opacity duration-500 data-[show=full]:opacity-100 data-[show=off]:hidden" />
}
