import { memo, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react"
import { useSearchParams } from "react-router"
import { IconArrowDown, IconCopy, IconFileText } from "@tabler/icons-react"
import { cn } from "cn"

import { api } from "@/api/client"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { SearchInput } from "@/components/ui/fields"
import { Empty, ErrorNote, Panel, Skeleton } from "@/components/ui/panel"
import { Segmented } from "@/components/ui/segmented"
import { clock, int } from "@/lib/format"
import { copyText } from "./copy"
import { addFrame, asText, filterLines, followLog, LEVEL, type Line, type Show } from "./log-data"

const PAGE = 1000

export default function LogView() {
  const [lines, setLines] = useState<Line[]>([]), [status, setStatus] = useState<"connecting" | "live" | "lost">("connecting")
  useEffect(() => {
    const stop = new AbortController()
    void followLog(api, (f) => setLines((v) => addFrame(v, f)), (live) => setStatus(live ? "live" : "lost"), stop.signal)
    return () => stop.abort()
  }, [])

  // the filter is in the address, so a link can open the errors
  const [params, setParams] = useSearchParams()
  const show: Show = params.get("show") === "warn" ? "warn" : params.get("show") === "err" ? "err" : "all", query = params.get("q") ?? ""
  const set = (key: "show" | "q", value: string) => {
    setLimit(PAGE); setHeld(null)
    setParams((p) => { if (value) p.set(key, value); else p.delete(key); return p }, { replace: true })
  }

  // scrolled up: hold what is on screen still until "Latest"
  const [held, setHeld] = useState<Line[] | null>(null), [limit, setLimit] = useState(PAGE)
  const source = held ?? lines, box = useRef<HTMLDivElement>(null)
  const matched = useMemo(() => filterLines(source, show, query), [source, show, query])
  const shown = matched.slice(-limit), earlier = matched.length - shown.length
  const counts = useMemo(() => ({ warn: source.filter((l) => l.level === "warn").length, err: source.filter((l) => l.level === "err").length }), [source])
  const behind = held ? lines.length - lines.findLastIndex((l) => l.id <= (held.at(-1)?.id ?? 0)) - 1 : 0

  useLayoutEffect(() => { const el = box.current; if (el && !held) el.scrollTop = el.scrollHeight }, [shown, held])
  const onScroll = () => {
    const el = box.current
    if (!el) return
    const atEnd = el.scrollHeight - el.scrollTop - el.clientHeight < 24
    if (atEnd && held) setHeld(null)
    else if (!atEnd && !held) setHeld(lines)
  }
  const latest = () => { setHeld(null); setLimit(PAGE) }

  return (
    <div className="flex h-full min-h-0 flex-col gap-3">
      <div className="flex flex-wrap items-center gap-2">
        <SearchInput label="Filter the log" value={query} onChange={(e) => set("q", e.target.value)} className="min-w-52 flex-1 md:max-w-96" />
        <Segmented label="Show" value={show} onChange={(v) => set("show", v === "all" ? "" : v)}
          options={[{ value: "all", label: "Everything" }, { value: "warn", label: "Warnings", count: counts.warn }, { value: "err", label: "Errors", count: counts.err }]} />
        <Button className="ml-auto" disabled={!shown.length} onClick={() => void copyText(asText(shown), `${int(shown.length)} lines copied`)}><IconCopy />Copy</Button>
      </div>
      {status === "lost" ? <ErrorNote>The log stream dropped. {lines.length ? "These are the lines read so far. " : ""}Trying again every 2 seconds.</ErrorNote> : null}
      <Panel signal={counts.err} light="var(--err)" className="min-h-0 flex-1 overflow-hidden" bodyClassName="relative flex flex-col p-0 pt-0">
        {status === "connecting" && !lines.length ? <div className="grid gap-2 p-4">{[0, 1, 2, 3, 4].map((i) => <Skeleton key={i} className="h-5" />)}</div>
          : !shown.length ? <Empty icon={<IconFileText />} title={lines.length ? "No line matches" : "No log lines yet"} action={show !== "all" || query ? <Button onClick={() => { setLimit(PAGE); setHeld(null); setParams({}, { replace: true }) }}>Show everything</Button> : undefined}>
              {lines.length ? (show === "err" ? "No errors among the lines read." : show === "warn" ? "No warnings among the lines read." : "Try other words.") : "Lines appear here as the server writes them."}
            </Empty>
          : (
            <div ref={box} onScroll={onScroll} onClick={(e) => { if (!held && (e.target as Element).closest("[aria-expanded]")) setHeld(lines) }} role="log" aria-label="Server log" aria-live="off" tabIndex={0} className="min-h-0 flex-1 overflow-y-auto pt-1 pb-12">
              {earlier > 0 ? <div className="px-4 py-2"><Button size="sm" onClick={() => { setHeld(source); setLimit(limit + PAGE) }}>Show {int(Math.min(PAGE, earlier))} earlier lines</Button></div> : null}
              {shown.map((l) => <Row key={l.id} line={l} />)}
            </div>
          )}
        {held && shown.length ? (
          <Button onClick={latest} className="absolute bottom-3 left-1/2 -translate-x-1/2 shadow-float"><IconArrowDown />Latest{behind > 0 ? <span className="num text-fg-3">{int(behind)} new</span> : null}</Button>
        ) : null}
      </Panel>
    </div>
  )
}

/** Longer lines (status lines are often a screenful of JSON) start folded. */
const FOLD = 320

const Row = memo(function Row({ line: l }: { line: Line }) {
  const [open, setOpen] = useState(false), long = l.text.length > FOLD
  return (
    <div className={cn("flex flex-wrap items-baseline gap-x-3 px-4 py-0.5 hover:bg-hover sm:flex-nowrap", l.level === "err" && "bg-err/8", l.level === "warn" && "bg-warn/8")}>
      <time className="num w-15 shrink-0 text-sm text-fg-3" title={new Date(l.t * 1000).toLocaleString("en-GB")}>{clock(l.t)}</time>
      <span className="w-13 shrink-0 text-sm text-fg-3">{l.src}</span>
      <p className="min-w-0 basis-full font-mono text-sm whitespace-pre-wrap break-words sm:basis-0 sm:grow">
        {LEVEL[l.level] ? <Badge tone={l.level === "err" ? "err" : "warn"} className="mr-2 align-text-bottom font-sans">{LEVEL[l.level]}</Badge> : null}
        {long && !open ? `${l.text.slice(0, FOLD)}… ` : `${l.text} `}
        {long ? <button type="button" aria-expanded={open} onClick={() => setOpen(!open)} className="rounded-sm font-sans text-fg-2 underline underline-offset-3 hover:text-fg">{open ? "Show less" : "Show all"}</button> : null}
      </p>
    </div>
  )
})
