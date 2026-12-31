import { memo, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react"
import { useSearchParams } from "react-router"
import { IconArrowDown, IconChevronRight, IconCopy, IconFileText } from "@tabler/icons-react"
import { cn } from "cn"

import { api } from "@/api/client"
import type { LogStreamFrame } from "@/api/types"
import { Rows } from "@/components/motion"
import { still } from "@/components/motion/clock"
import { Badge, Status } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { SearchInput } from "@/components/ui/fields"
import { countOf, escEmpties } from "@/components/ui/find"
import { Empty, ErrorNote, Panel, Skeleton } from "@/components/ui/panel"
import { Segmented } from "@/components/ui/segmented"
import { clock, int } from "@/lib/format"
import { paced } from "@/lib/paced"
import { slotBg } from "@/lib/slots"
import { useShortcuts } from "@/lib/useShortcuts"
import { copyText } from "./copy"
import { addFrames, asText, filterLines, foldLines, followLog, LEVEL, moments, troubles, wordsOf, type Entry, type Kind, type Line, type Show } from "./log-data"

/** Lines drawn at once: a thousand held the page up for as long as it takes to notice. */
const PAGE = 300

export default function LogView() {
  const [lines, setLines] = useState<Line[]>([]), [status, setStatus] = useState<"connecting" | "live" | "lost">("connecting")
  useEffect(() => {
    const stop = new AbortController()
    let came: LogStreamFrame[] = []
    const drawn = paced(() => { const all = came; came = []; setLines((v) => addFrames(v, all)) }, 100)
    void followLog(api, (f) => { came.push(f); drawn.ask() }, (live) => setStatus(live ? "live" : "lost"), stop.signal)
    return () => { stop.abort(); drawn.stop() }
  }, [])

  // the filter is in the address, so a link can open the errors
  const [params, setParams] = useSearchParams()
  const search = useRef<HTMLInputElement>(null)
  useShortcuts({ "/": (e) => { e.preventDefault(); search.current?.select() } })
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

  const entries = useMemo(() => foldLines(shown), [shown]), spans = useMemo(() => moments(matched), [matched]), kinds = useMemo(() => troubles(source), [source])
  const most = Math.max(1, ...spans.map((m) => m.info + m.warn + m.err))
  const jump = (id: number) => {
    setHeld(source); setLimit(Infinity)
    requestAnimationFrame(() => { const rows = [...(box.current?.querySelectorAll<HTMLElement>("[data-id]") ?? [])]; (rows.findLast((r) => Number(r.dataset.id) <= id) ?? rows[0])?.scrollIntoView({ block: "start", behavior: still() ? "auto" : "smooth" }) })
  }

  return (
    <div className="flex h-full min-h-0 flex-col gap-3">
      <div className="flex flex-wrap items-center gap-2">
        <SearchInput ref={search} label="Filter the log" count={countOf(!!query.trim(), matched.length, source.length)} value={query} onChange={(e) => set("q", e.target.value)} onKeyDown={escEmpties(query, () => set("q", ""))} className="min-w-52 flex-1 md:max-w-96" />
        <Segmented label="Show" value={show} onChange={(v) => set("show", v === "all" ? "" : v)}
          options={[{ value: "all", label: "Everything" }, { value: "warn", label: "Warnings", count: counts.warn }, { value: "err", label: "Errors", count: counts.err }]} />
        <span className="ml-auto flex items-center gap-3">
          <span role="status" className="text-sm"><Status tone={status === "lost" ? "err" : held ? "neutral" : status === "live" ? "ok" : "neutral"} live={status === "live" && !held}>{status === "lost" ? "Not connected" : status === "connecting" ? "Connecting" : held ? "Standing still" : "Following"}</Status></span>
          <Button disabled={!matched.length} onClick={() => void copyText(asText(matched), `${int(matched.length)} lines copied`)}><IconCopy />Copy</Button>
        </span>
      </div>
      {status === "lost" ? <ErrorNote>The log stream dropped. {lines.length ? "These are the lines read so far. " : ""}Trying again every 2 seconds.</ErrorNote> : null}
      <div className={cn("grid min-h-0 flex-1 gap-4", kinds.length > 0 && "xl:grid-cols-[minmax(0,1fr)_20rem]")}>
        <Panel signal={counts.err} light="var(--err)" className="min-h-0" bodyClassName="overflow-hidden relative flex flex-col p-0 pt-0">
          {status === "connecting" && !lines.length ? <div className="grid gap-2 p-4">{[0, 1, 2, 3, 4].map((i) => <Skeleton key={i} className="h-5" />)}</div>
            : !shown.length ? <Empty icon={<IconFileText />} title={lines.length ? "No line matches" : "No log lines yet"} action={show !== "all" || query ? <Button onClick={() => { setLimit(PAGE); setHeld(null); setParams({}, { replace: true }) }}>Show everything</Button> : undefined}>
                {lines.length ? (show === "err" ? "No errors among the lines read." : show === "warn" ? "No warnings among the lines read." : "Try other words.") : "Lines appear here as the server writes them."}
              </Empty>
            : (
              <>
                {spans.length ? (
                  <div className="border-b border-line px-4 pt-3 pb-1.5">
                    <ol aria-label="Lines over time. A press goes there." className="flex h-10 items-end gap-px">
                      {spans.map((m, i) => (
                        <li key={i} className="h-full min-w-0 flex-1">
                          <button type="button" disabled={m.id === null} onClick={() => jump(m.id!)} title={`${clock(m.from)} to ${clock(m.to)}: ${int(m.info + m.warn + m.err)} lines${m.warn ? `, ${m.warn} ${m.warn === 1 ? "warning" : "warnings"}` : ""}${m.err ? `, ${m.err} ${m.err === 1 ? "error" : "errors"}` : ""}`}
                            aria-label={`Go to ${clock(m.from)}, ${m.info + m.warn + m.err} lines`} className="flex h-full w-full flex-col justify-end enabled:hover:bg-hover">
                            {/* the root keeps a quiet minute visible beside a loud one; a warning or error is never thinner than a line */}
                            {m.err ? <i className="w-full bg-err" style={{ height: `max(3px, ${Math.sqrt(m.err / most) * 60}%)` }} /> : null}
                            {m.warn ? <i className="w-full bg-warn" style={{ height: `max(3px, ${Math.sqrt(m.warn / most) * 60}%)` }} /> : null}
                            <i className="w-full bg-fg-3/55 transition-[height] duration-500" style={{ height: m.info ? `max(2px, ${Math.sqrt(m.info / most) * 70}%)` : 0 }} />
                          </button>
                        </li>
                      ))}
                    </ol>
                    <p className="num mt-1 flex justify-between text-xs text-fg-3"><span>{clock(spans[0].from)}</span><span>{int(matched.length)} lines</span><span>{clock(spans.at(-1)!.to)}</span></p>
                  </div>
                ) : null}
                <div ref={box} onScroll={onScroll} onClick={(e) => { if (!held && (e.target as Element).closest("[aria-expanded]")) setHeld(lines) }} role="log" aria-label="Server log" aria-live="off" tabIndex={0} className="min-h-0 flex-1 overflow-y-auto py-2">
                  {earlier > 0 ? <div className="px-4 py-2"><Button size="sm" onClick={() => { setHeld(source); setLimit(limit + PAGE) }}>Show {int(Math.min(PAGE, earlier))} earlier lines</Button></div> : null}
                  {entries.map((e) => (e.lines.length === 1 ? <Row key={e.key} line={e.lines[0]} query={query} /> : <Several key={e.key} entry={e} query={query} />))}
                </div>
              </>
            )}
          {held && shown.length ? (
            <Button onClick={latest} className="absolute bottom-3 left-1/2 -translate-x-1/2 shadow-float"><IconArrowDown />Latest{behind > 0 ? <span className="num text-fg-3">{int(behind)} new</span> : null}</Button>
          ) : null}
        </Panel>
        {kinds.length ? (
          <Panel title="Warnings and errors" className="min-h-0 max-xl:hidden" bodyClassName="overflow-y-auto px-2 pb-16"><Kinds kinds={kinds} onPick={(find) => set("q", find)} /></Panel>
        ) : null}
      </div>
    </div>
  )
}

/** Each kind of warning and error by its newest line, and how often it came. */
function Kinds({ kinds, onPick }: { kinds: Kind[]; onPick(find: string): void }) {
  return (
    <Rows label="Warnings and errors by kind">
      {kinds.map((k) => (
        <li key={k.key}>
          <button type="button" onClick={() => onPick(k.find)} title={k.line.text} className="flex w-full items-baseline gap-2 rounded-sm px-2 py-1.5 text-left text-sm hover:bg-hover">
            <i aria-hidden="true" className={cn("size-2 shrink-0 rounded-xs", k.level === "err" ? "bg-err" : "bg-warn")} />
            <span className="line-clamp-2 min-w-0 flex-1 text-fg-2 [overflow-wrap:anywhere]"><span className="sr-only">{LEVEL[k.level]}: </span>{k.text}</span>
            {k.count > 1 ? <span className="num shrink-0">{int(k.count)} times</span> : null}
          </button>
        </li>
      ))}
    </Rows>
  )
}

/** Longer lines (status lines are often a screenful of JSON) start folded. */
const FOLD = 320
const KINDS = { plain: "text-fg-2", name: "text-fg-3", figure: "text-fg", found: "rounded-xs bg-warn/30 text-fg" }

/** Many lines of the same few shapes: the last one stands for them all. */
function Several({ entry, query }: { entry: Entry; query: string }) {
  const [open, setOpen] = useState(false), last = entry.lines.at(-1)!
  return (
    <div data-id={entry.key} className={cn("border-l-2", open ? "border-line-strong" : "border-transparent")}>
      {open ? entry.lines.map((l) => <Row key={l.id} line={l} query={query} />) : <Row line={last} query={query} />}
      <button type="button" aria-expanded={open} onClick={() => setOpen(!open)} className="num ml-3.5 flex min-h-7 items-center gap-1.5 rounded-sm pr-2 text-sm text-fg-3 hover:text-fg sm:ml-34.5">
        <IconChevronRight aria-hidden="true" className={cn("size-4 transition-transform", open && "-rotate-90")} />{open ? "Show only the last" : `${int(entry.lines.length - 1)} more like it before${entry.shapes > 1 ? `, of ${entry.shapes} kinds` : ""}, since ${clock(entry.lines[0].t)}`}
      </button>
    </div>
  )
}

const Row = memo(function Row({ line: l, query }: { line: Line; query: string }) {
  const [open, setOpen] = useState(false), long = l.text.length > FOLD, slot = /^s(\d+) (?:read|done)\b/.exec(l.text)
  return (
    <div data-id={l.id} className={cn("relative flex flex-wrap items-baseline gap-x-3 px-4 py-0.5 hover:bg-hover sm:flex-nowrap", l.level === "err" && "bg-err/8", l.level === "warn" && "bg-warn/8")}>
      {l.level !== "info" ? <i aria-hidden="true" className={cn("absolute inset-y-0 left-0 w-0.5", l.level === "err" ? "bg-err" : "bg-warn")} /> : null}
      <time className="num w-15 shrink-0 text-sm text-fg-3" title={new Date(l.t * 1000).toLocaleString("en-GB")}>{clock(l.t)}</time>
      <span className="w-13 shrink-0 text-sm text-fg-3">{l.src}</span>
      <p className="min-w-0 basis-full font-mono text-sm whitespace-pre-wrap break-words sm:basis-0 sm:grow">
        {LEVEL[l.level] ? <Badge tone={l.level === "err" ? "err" : "warn"} className="mr-2 align-text-bottom font-sans">{LEVEL[l.level]}</Badge> : null}
        {slot ? <i aria-hidden="true" title={`Slot ${slot[1]}`} className={cn("mr-2 inline-block size-2 rounded-xs", slotBg(Number(slot[1]) - 1))} /> : null}
        {wordsOf(long && !open ? `${l.text.slice(0, FOLD)}…` : l.text, query).map((w, i) => (w.kind === "found" ? <mark key={i} className={KINDS.found}>{w.text}</mark> : <span key={i} className={KINDS[w.kind]}>{w.text}</span>))}{" "}
        {long ? <button type="button" aria-expanded={open} onClick={() => setOpen(!open)} className="rounded-sm font-sans text-fg-2 underline underline-offset-3 hover:text-fg">{open ? "Show less" : "Show all"}</button> : null}
      </p>
    </div>
  )
})
