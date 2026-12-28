// The page of a reply, running (preview.ts says what it may).
import { useEffect, useLayoutEffect, useRef, useState } from "react"
import { cn } from "cn"

import { Button } from "@/components/ui/button"
import { frameDoc, hosts } from "./preview"

const LOW = 96, HIGH = 560

export default function PageView({ source, narrow, full, onFail }: { source: string; narrow: boolean; full: boolean; onFail(why: string): void }) {
  const frame = useRef<HTMLIFrameElement>(null), area = useRef<HTMLDivElement>(null), [height, setHeight] = useState(240), [net, setNet] = useState(false), [near, setNear] = useState(false)
  const from = hosts(source), shut = from.length > 0 && !net, fail = useRef(onFail)
  useLayoutEffect(() => { fail.current = onFail })
  // one that is far away in a long conversation does not run
  useEffect(() => {
    const seen = new IntersectionObserver(([e]) => { if (e?.isIntersecting) { setNear(true); seen.disconnect() } }, { rootMargin: "400px" })
    seen.observe(area.current!)
    return () => seen.disconnect()
  }, [])
  useEffect(() => {
    let first = true
    const hear = (e: MessageEvent) => {
      if (!frame.current || e.source !== frame.current.contentWindow || !e.data || e.data.basaltPreview !== 1) return
      if (typeof e.data.height === "number" && Number.isFinite(e.data.height)) setHeight(Math.min(HIGH, Math.max(LOW, e.data.height)))
      if (typeof e.data.error === "string" && first && !shut) { first = false; fail.current(e.data.error.slice(0, 500)) }
    }
    window.addEventListener("message", hear)
    return () => window.removeEventListener("message", hear)
  }, [shut])
  return (
    <>
      {shut ? (
        <div className="flex flex-wrap items-center gap-x-3 gap-y-2 border-b border-line px-3 py-2 text-sm text-fg-2">
          <p className="min-w-0 flex-1 text-pretty">It loads parts from {from.slice(0, 3).join(", ")}{from.length > 3 ? ` and ${from.length - 3} more` : ""}. Previews have no internet unless you allow it.</p>
          <Button size="sm" onClick={() => { setNet(true); onFail("") }}>Allow internet</Button>
        </div>
      ) : null}
      <div ref={area} className={cn("flex justify-center", narrow && "bg-raised", full && "min-h-0 flex-1")}>
        {near ? (
          <iframe key={String(net)} ref={frame} title="Preview of the page" sandbox="allow-scripts allow-forms" referrerPolicy="no-referrer" srcDoc={frameDoc(source, net)}
            className={cn("block w-full border-0 bg-[#fff] [color-scheme:light]", narrow && "max-w-97.5")} style={{ height: full ? "100%" : height }} />
        ) : <div style={{ height }} />}
      </div>
    </>
  )
}
