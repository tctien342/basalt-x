import { Activity, useEffect, useLayoutEffect, useRef, useState } from "react"
import { cn } from "cn"
import { useLocation } from "react-router"

import { useEngine } from "@/app/engine"
import { useJob } from "@/features/train/bits"
import { useMediaQuery } from "@/lib/useMediaQuery"
import { useIsAway } from "./away"
import { places, sceneData } from "./feed"
import { createScene, type Scene } from "./scene"
import { useShow } from "./show"
import { spot } from "./spot"

/** How long it takes to go, ms. */
const GOES = 900
/**
 * The 3D picture behind the whole app. Where something wants nothing behind it (`useNoGround`: a chat, the answers of a comparison) it darkens and is then not there at all: its effects are ended, so it has no loop, asks for no
 * frame and holds no memory of the graphics card. When it is wanted again it is made anew and fades in.
 */
export function Backdrop() {
  const away = useIsAway(), [gone, setGone] = useState(away)
  useEffect(() => { const t = setTimeout(() => setGone(away), away ? GOES : 0); return () => clearTimeout(t) }, [away])
  return <div aria-hidden="true" className={cn("pointer-events-none absolute inset-0 -z-10 transition-opacity duration-900 motion-reduce:transition-none", away && "opacity-0")}><Activity mode={away && gone ? "hidden" : "visible"}><Picture /></Activity></div>
}

/** A page that marks a `data-stage` area gets it there in full (`calm`: at half the frames); behind the other pages it is dim. Without WebGL there is simply no picture. */
function Picture() {
  const { frame, live } = useEngine(), { pathname } = useLocation(), show = useShow()
  // the names of a pack, one by one, only where they can be seen
  const trainer = useJob(show?.job.pack && pathname === "/" ? show.job.id : null).data?.trainer
  const box = useRef<HTMLDivElement>(null), scene = useRef<Scene | null>(null), tiers = useRef<number[]>([]), [lost, setLost] = useState(0), [up, setUp] = useState(0)
  const inset = useRef({ left: 320, top: 138, right: 352, bottom: 240 })   // the Overview's, until it was measured
  const still = useMediaQuery("(prefers-reduced-motion: reduce)")

  useEffect(() => {
    // a canvas of its own each time: a released WebGL context cannot be used again
    const canvas = document.createElement("canvas"), here = box.current!          // its loop may ask once more when the ref is already empty
    canvas.className = "absolute inset-0 size-full"
    here.append(canvas)
    const measure = () => {
      const c = canvas.getBoundingClientRect(), stage = document.querySelector<HTMLElement>("[data-stage]"), mark = stage?.getBoundingClientRect()
      // noted here and not asked with :has() in the style, which the browser would check again for every word a reply gets
      here.dataset.show = mark ? "full" : "dim"
      const m = (document.getElementById("main") ?? canvas).getBoundingClientRect(), wide = innerWidth >= 1024
      if (mark && wide) inset.current = { left: mark.left - m.left, top: mark.top - m.top, right: m.right - mark.right, bottom: m.bottom - mark.bottom }
      // on the other pages it stays where the Overview has it
      const i = wide ? inset.current : { left: 0, top: 310, right: 0, bottom: m.height - 598 }
      const s = mark ?? { left: m.left + i.left, top: m.top + i.top, width: m.width - i.left - i.right, height: m.height - i.top - i.bottom }
      return { x: s.left - c.left, y: s.top - c.top, w: Math.max(200, s.width), h: Math.max(200, s.height), calm: stage?.dataset.stage === "calm", dim: !stage, snap: !wide }
    }
    // six times a second are enough where the picture glides to its place; on a phone it is tied to the page that scrolls
    let place = measure(), next = 0
    const layout = () => {
      const now = performance.now()
      if (place.snap || now > next) { place = measure(); next = now + 160 }
      return { ...place, spot: spot.part }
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
    tiers.current = places(frame.experts_map, tiers.current)
    scene.current?.update(sceneData(frame, show, trainer, live, tiers.current))
  }, [frame, show, trainer, live, still, lost, up])

  return <div ref={box} className="absolute inset-0 overflow-hidden opacity-20 transition-opacity duration-500 data-[show=full]:opacity-100" />
}
