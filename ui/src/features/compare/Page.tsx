// A page or a drawing in its card: while it is written as far as it is, then a picture of it, and when somebody runs it the page itself. Only one runs at a time (pictures.ts).
import { createContext, useContext, useEffect, useId, useMemo, useRef, useState, useSyncExternalStore } from "react"
import { IconPlayerPlayFilled, IconPlayerStopFilled } from "@tabler/icons-react"
import { cn } from "cn"

import { Cover, GrowingView, LiveView, PageError, Stopped, Wants } from "@/features/chat/live-view"
import type { GrowingPage, Width } from "@/features/chat/live-page"
import { hosts } from "@/features/chat/preview"
import type { Kind } from "./kinds"
import { keyOf, picture, pictures, runner, trouble, type Pic } from "./pictures"

/** Something lies over the cards: what is written behind it is not drawn. */
export const Covered = createContext(false)
const TILES = "bg-[repeating-conic-gradient(#f1f1f1_0_25%,#fff_0_50%)] bg-[length:20px_20px]"

export function Page({ source, writing, kind, width, title, zoom = 1, large = false, onSeen, className }: {
  source: string; /** More of it may come. */ writing: boolean; kind: Kind; width: Width; title: string; zoom?: number; /** It has the whole window and runs by itself. */ large?: boolean; /** Something of it can be seen. */ onSeen(): void; className?: string
}) {
  const id = useId(), svg = kind === "svg", covered = useContext(Covered), box = useRef<HTMLDivElement>(null), growing = useRef<GrowingPage>(null)
  const key = useMemo(() => (writing || !source ? "" : keyOf(source, kind, width)), [writing, source, kind, width])
  const pic = useSyncExternalStore(pictures.subscribe, () => (key ? pictures.at(key) : undefined)), runs = useSyncExternalStore(runner.subscribe, () => runner.now() === id)
  const [near, setNear] = useState(typeof IntersectionObserver === "undefined"), [last, setLast] = useState<Pic>(), [there, setThere] = useState<string>(), [grows, setGrows] = useState(writing), [grown, setGrown] = useState(false), [live, setLive] = useState(false), [net, setNet] = useState(false)
  if (pic && pic !== last) setLast(pic)
  if (writing && !grows) { setGrows(true); setGrown(false); setLast(undefined); setThere(undefined) }
  // the picture before it stays until the next one is made, as when the width is changed
  const shown = writing ? undefined : pic ?? last, seen = !!shown?.url && there === shown.url || !!shown?.fault
  if (grows && !writing && seen) setGrows(false)
  if (!runs && live) setLive(false)

  useEffect(() => {
    if (typeof IntersectionObserver === "undefined") return
    const eye = new IntersectionObserver(([e]) => { if (!e) return; setNear(e.isIntersecting); if (!e.isIntersecting) runner.leave(id) })
    eye.observe(box.current!)
    return () => { eye.disconnect(); runner.leave(id) }
  }, [id])
  // also when it begins or ends to run: one that has no picture yet gets it then, and does not leave an empty card when another is run
  useEffect(() => {
    if (!key || !near) return
    const stop = new AbortController()
    picture(source, kind, width, stop.signal).catch(() => { /* not wanted any more */ })
    return () => stop.abort(new Error("away"))
  }, [key, near, source, kind, width, runs])
  // one that wants something from outside fails for want of that, not by a fault of its own
  const says = useMemo(() => (error: string, lines: number[]) => { if (net || !hosts(source).length) trouble.note(source, error, lines) }, [net, source]), had = pic?.url ? pic : undefined
  useEffect(() => { if (had?.error) says(had.error, had.lines ?? []) }, [had, says])
  const some = grown || seen || live
  useEffect(() => { if (some) onSeen() }, [some, onSeen])
  const whole = !!key
  useEffect(() => { if (large && whole) runner.take(id) }, [large, whole, id])

  const run = (open = false) => { setNet(open); runner.take(id) }, wants = useMemo(() => (key && !runs ? hosts(source) : []), [key, runs, source])
  return (
    <div className={cn("flex min-h-0 flex-col", className)}>
      {wants.length && shown ? <Wants hosts={wants} onAllow={() => run(true)} /> : null}
      <div ref={box} className="group/page relative min-h-0 flex-1 overflow-hidden bg-raised">
        {grows ? <GrowingView ref={growing} source={source} writing={writing} picture={svg} width={width} title={title} paused={!writing || (covered && !large)} onSeen={() => setGrown(true)} /> : null}
        {some ? null : <Cover source={source} gone={false} />}
        {shown?.url ? (
          <div aria-hidden={live || undefined} className={cn("absolute inset-0", svg && `${TILES} p-4`)}>
            <img src={shown.url} alt={title} draggable={false} onLoad={() => setThere(shown.url)} onClick={() => run()} className={cn("size-full object-contain transition-opacity duration-150", there !== shown.url && "opacity-0")} />
          </div>
        ) : null}
        {shown?.fault && !runs ? <Stopped title="There is no picture of it" onRun={() => run()}>{shown.fault}</Stopped> : null}
        {runs && key ? <LiveView key={String(net)} source={source} picture={svg} width={width} full={large} title={title} zoom={zoom} net={net} focused={!large} onSeen={() => setLive(true)} onFault={says} className="absolute inset-0 transition-opacity duration-150" /> : null}
        {runs && !large ? <Button label="Stop" title={title} always onClick={() => runner.leave(id)}><IconPlayerStopFilled /></Button>
          : shown?.url && !runs ? <Button label="Run" title={title} always={shown.moves} onClick={() => run()}><IconPlayerPlayFilled /></Button> : null}
      </div>
      {shown?.url && shown.error && !wants.length && !runs ? <PageError>{shown.error}</PageError> : null}
    </div>
  )
}

/** At the corner of a picture. One that moves shows it always, the others when somebody points at them or the keys come to it. */
function Button({ label, title, always, onClick, children }: { label: string; title: string; always: boolean; onClick(): void; children: React.ReactNode }) {
  return (
    <button type="button" aria-label={`${label} ${title}`} onClick={onClick}
      className={cn("absolute right-2 bottom-2 flex h-7 items-center rounded-full border border-line-strong bg-surface px-1.5 text-sm font-medium text-fg shadow-float transition-opacity hover:bg-raised focus-visible:opacity-100 [&_svg]:size-3.5", always ? "opacity-100" : "opacity-0 group-hover/page:opacity-100 pointer-coarse:opacity-100")}>
      {children}<span className="max-w-0 overflow-hidden whitespace-nowrap transition-[max-width] duration-150 group-hover/page:max-w-16 [button:focus-visible>&]:max-w-16"><span className="px-1.5">{label}</span></span>
    </button>
  )
}
