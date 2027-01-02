// The page of a reply, running (preview.ts says what it may).
import { useEffect, useLayoutEffect, useRef, useState } from "react"
import { cn } from "cn"

import { Button } from "@/components/ui/button"
import { heard, shownOf, sizesOf, startOf } from "./frame-size"
import { frameDoc, hosts, svgOf } from "./preview"

/** The width of a phone. */
const PHONE = 390

/** `run`: another number runs it again, at the height it has. */
export function PageView({ source, run, narrow, full, onFail }: { source: string; run: number; narrow: boolean; full: boolean; onFail(why: string): void }) {
  const frame = useRef<HTMLIFrameElement>(null), area = useRef<HTMLDivElement>(null), [net, setNet] = useState(false), [near, setNear] = useState(false)
  const [kept, setKept] = useState({ of: source, hosts: [] as string[] }), from = [...new Set([...hosts(source), ...(kept.of === source ? kept.hosts : [])])], shut = from.length > 0 && !net, fail = useRef(onFail)
  useLayoutEffect(() => { fail.current = onFail })
  const [room, setRoom] = useState({ width: 0, tall: 0 }), sizes = sizesOf({ width: narrow ? Math.min(PHONE, room.width) : room.width, tall: room.tall, phone: narrow, svg: svgOf(source) }), [height, setHeight] = useState(() => startOf(sizes))
  if (height.base !== sizes.base || height.most !== sizes.most) setHeight(startOf(sizes))
  useLayoutEffect(() => {
    if (full) return
    // on a phone the window of this page keeps its height while the browser's bars come and go; a bar for scrolling is no new place
    const look = () => { const width = area.current?.clientWidth ?? 0, tall = document.documentElement.clientHeight; if (width) setRoom((r) => (Math.abs(r.width - width) < 20 && Math.abs(r.tall - tall) < 20 ? r : { width, tall })) }
    look()
    const seen = new ResizeObserver(look)
    seen.observe(area.current!)
    window.addEventListener("resize", look)
    return () => { seen.disconnect(); window.removeEventListener("resize", look) }
  }, [full])
  // one that is far away in a long conversation does not run; it does before it is seen, so that it has its height by then. The margin counts only for the box that scrolls it
  useEffect(() => {
    const seen = new IntersectionObserver(([e]) => { if (e?.isIntersecting) { setNear(true); seen.disconnect() } }, { root: area.current!.closest(".chat-scroll"), rootMargin: "600px 0px" })
    seen.observe(area.current!)
    return () => seen.disconnect()
  }, [])
  useEffect(() => {
    let first = true
    const hear = (e: MessageEvent) => {
      if (!frame.current || e.source !== frame.current.contentWindow || !e.data || e.data.basaltPreview !== 1) return
      const { height: high, view } = e.data
      if (Number.isFinite(high) && Number.isFinite(view)) setHeight((h) => heard(h, high, view))
      // what was kept from it although nothing in its text says so
      const { blocked } = e.data
      if (!net && typeof blocked === "string" && /^[\w.-]{1,100}$/.test(blocked)) setKept((k) => (k.of !== source ? { of: source, hosts: [blocked] } : k.hosts.includes(blocked) || k.hosts.length > 9 ? k : { of: source, hosts: [...k.hosts, blocked] }))
      if (typeof e.data.error === "string" && first && !shut) { first = false; fail.current(e.data.error.slice(0, 500)) }
    }
    window.addEventListener("message", hear)
    return () => window.removeEventListener("message", hear)
  }, [shut, run, net, source])
  useEffect(() => { frame.current?.contentWindow?.postMessage({ basaltSize: 1 }, "*") }, [height.at, height.most])
  return (
    <>
      {shut ? (
        <div className="flex flex-wrap items-center gap-x-3 gap-y-2 border-b border-line px-3 py-2 text-sm text-fg-2">
          <p className="min-w-0 flex-1 text-pretty">It loads parts from {from.slice(0, 3).join(", ")}{from.length > 3 ? ` and ${from.length - 3} more` : ""}. Previews have no internet unless you allow it.</p>
          <Button size="sm" onClick={() => { setNet(true); onFail("") }}>Allow internet</Button>
        </div>
      ) : null}
      <div ref={area} className={cn("flex justify-center overflow-hidden", narrow && "bg-raised", full && "min-h-0 flex-1")} style={full ? undefined : { height: shownOf(height) }}>
        {near ? (
          <iframe key={`${net} ${run}`} ref={frame} title="Preview of the page" sandbox="allow-scripts allow-forms" referrerPolicy="no-referrer" srcDoc={frameDoc(source, net)}
            className={cn("block w-full border-0 bg-[#fff] [color-scheme:light]", "shrink-0")} style={{ height: full ? "100%" : height.at, maxWidth: narrow ? PHONE : undefined }} />
        ) : null}
      </div>
    </>
  )
}
