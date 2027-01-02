// Comparison: one prompt, several aliases, their outputs beside each other.
import { useEffect, useMemo, useRef, useState, type RefObject } from "react"
import { IconArrowLeft, IconEye, IconGripVertical, IconEyeOff, IconHistory, IconPhotoShare, IconPlus } from "@tabler/icons-react"
import { cn } from "cn"
import { Link, useNavigate, useParams } from "react-router"

import { Page } from "@/app/page"
import { Avatar } from "@/components/avatar"
import { Button } from "@/components/ui/button"
import { tried } from "@/components/ui/failure"
import { Switch } from "@/components/ui/fields"
import { Empty, Panel, Skeleton } from "@/components/ui/panel"
import { Segmented } from "@/components/ui/segmented"
import { Pop } from "@/features/chat/send-while"
import type { Width } from "@/features/chat/live-page"
import { KIND_ICON, ViewChoice, WidthChoice } from "./choices"
import { AddAlias } from "./AddAlias"
import { useArrange } from "./arrange"
import { Column, Head, levelBeside, nameOf, whosOf, type Who } from "./Column"
import { Composer, Strip } from "./Composer"
import { codeOf, EXAMPLES, isOpen, isOver, measuredOn, scaleOf, sideAt, tallyOf, withFile, type Run } from "./domain"
import { Large, type At } from "./Large"
import { createTogether, Together, type View } from "./Output"
import { Line, Lists, QueueList } from "./Lists"
import { Covered } from "./Page"
import { keyOf, remember } from "./pictures"
import { Holds } from "./Setting"
import { Share } from "./poster/Share"
import { compare, useCompare } from "./store"
import { useNoGround } from "@/scene/away"

const READS_MS = 4000

const BACK = <Link to="/compare" className="inline-flex min-h-9 shrink-0 items-center gap-1 rounded-sm text-fg-2 underline-offset-3 hover:text-fg hover:underline"><IconArrowLeft aria-hidden="true" className="size-4" />All comparisons</Link>

export default function ComparePage() {
  const { id = "" } = useParams(), go = useNavigate(), run = useCompare((s) => (s.run?.id === id ? s.run : null)), link = useCompare((s) => s.link), [list, setList] = useState<"top" | "setting" | null>(null), [asks, setAsks] = useState("")
  const open = useCompare((s) => (s.queue ? (s.queue.running ? 1 : 0) + s.queue.waiting.length : 0))
  useEffect(() => { void compare.open(); void compare.rows() }, [])
  useEffect(() => compare.watch(id), [id])
  useEffect(() => {
    const read = () => { if (!document.hidden) void compare.queue().catch(() => { /* the next one may come */ }) }
    read()
    const every = setInterval(read, READS_MS)
    return () => clearInterval(every)
  }, [])
  const show = (to: string) => void go(`/compare/${to}`), form = !id || asks === id
  return (
    <Page fill title="Comparison" note={id ? <span className="flex min-w-0 flex-wrap items-center gap-x-3">{BACK}{run && !run.prompt.startsWith(run.title.replace(/\s*…$/, "")) ? <span className="min-w-0 truncate">{run.title}</span> : null}</span> : "One prompt, several aliases, side by side"} className="flex flex-col gap-3"
      actions={<>{id ? <Button variant="ghost" onClick={() => void go("/compare")}><IconPlus /><span className="max-sm:sr-only">New</span></Button> : null}<Button variant="ghost" onClick={() => setList("top")}><IconHistory /><span className="max-sm:sr-only">Queue and history</span>{open ? <span className="num rounded-full bg-raised px-1.5 text-sm text-fg-2">{open}</span> : null}</Button></>}>
      {run && !form ? <Strip run={run} onOpen={() => { compare.reuse(run); setAsks(id) }} onRepeat={() => tried(compare.repeat().then((to) => { if (to) show(to) }))} /> : form ? <Composer from={id ? run : null} onSetting={() => setList("setting")} onRun={(to) => { setAsks(""); show(to) }} onClose={() => setAsks("")} /> : null}
      {!id ? <Welcome onAll={() => setList("top")} /> : run ? <Results key={id} run={run} onSetting={() => setList("setting")} /> : link === "missing"
        ? <Empty title="This comparison is not there" action={<Button onClick={() => void go("/compare")}>Make a new one</Button>}>It was deleted, or its address is not whole.</Empty>
        : <><Skeleton className="h-12 shrink-0" /><div className="grid min-h-0 flex-1 gap-3 md:grid-cols-2"><Skeleton className="min-h-40" /><Skeleton className="min-h-40 max-md:hidden" /></div>{link === "away" ? <p role="status" className="text-sm text-warn">The server does not answer. It is asked again.</p> : null}</>}
      <Lists open={list} onClose={() => setList(null)} shown={id} />
    </Page>
  )
}

/** How it goes on, in one line. */
function Course({ run, onSetting }: { run: Run; onSetting(): void }) {
  const away = useCompare((s) => s.link === "away"), over = run.sides.filter((s) => isOver(s.state)).length, all = run.sides.length, failed = run.sides.filter((s) => s.state === "failed").length, lost = run.sides.filter((s) => s.state === "failed" && !s.faulty).length, sound = tallyOf(run.sides), done = `${over} of ${all} done`
  const said = run.state === "queued" ? run.why === "hand" ? `The queue is paused. Place ${run.place ?? 1}` : run.why === "model" ? `Waits until ${run.waitsFor ?? run.model ?? "its model"} is in use again` : run.why === "engine" ? "The engine takes no requests now. It goes on by itself" : `In the queue, place ${run.place ?? 1}`
    : run.state === "paused" ? `${run.why === "hand" ? "Paused" : "Paused while a request runs"}. ${done}` : run.state === "running" ? run.why === "engine" ? `The engine takes no requests now. ${done}` : run.why === "busy" ? `Waits until the engine is free. ${done}` : run.why === "limit" ? `Rests to keep to the limit. ${done}` : done : run.state === "stopped" ? "Stopped" : sound ? `All done: ${sound}${lost ? `, ${lost} without an answer` : ""}` : failed ? `Finished, ${failed} of ${all} failed` : "All done"
  return (
    <div className="flex min-w-0 flex-1 flex-wrap items-center gap-x-3 gap-y-1 max-lg:basis-full lg:basis-72">
      <p role="status" className="flex min-w-0 items-center gap-x-2.5 text-sm text-fg-2">
        {away ? <span className="text-warn">The server does not answer. What is here stays, and it is asked again.</span> : <><span className="num max-w-full shrink-0">{said}{run.temperature === null ? null : <span className="ml-2.5 whitespace-nowrap text-fg-3">Temperature {run.temperature}</span>}</span>{isOpen(run.state) ? <span className="truncate text-fg-3 max-2xl:hidden">You may close this page, it goes on.</span> : null}</>}
      </p>
      {isOpen(run.state) && run.way !== "measured" ? <Holds onChange={onSetting} /> : null}
    </div>
  )
}

/** Side by side while each stays readable; the grid asks for the room it has, not for the window. Of three and of five the last one fills its line where there are two beside each other (`LONE`). */
const GRID: Record<number, string> = {
  2: "@2xl:grid-cols-2", 3: "@2xl:grid-cols-2 @5xl:grid-cols-3", 4: "@2xl:grid-cols-2 @min-[96rem]:grid-cols-4",
  5: "@2xl:grid-cols-2 @5xl:grid-cols-3", 6: "@2xl:grid-cols-2 @5xl:grid-cols-3",
}

/** The round button of the chat stands over the last corner: the figures there keep clear of it. */
const CORNER = "[&_[data-foot]]:pr-16", LONE = "@max-5xl:col-span-full"
/** With five the last cell of three columns is free: the place for a sixth, which takes no room from the others. */
const FREE = "@max-5xl:[&_[data-foot]]:pr-16"
/** A column while it is dragged lies over the others. */
const HELD = "data-[held]:z-20 data-[held]:shadow-float"
/** An empty place for one alias more. */
const PLACE = "grid place-items-center content-center gap-1.5 rounded-lg border border-dashed border-line-strong text-sm font-medium text-fg-3 transition-colors hover:border-ember hover:text-fg [&_svg]:size-5"

function Results({ run, onSetting }: { run: Run; onSetting(): void }) {
  const models = useCompare((s) => s.models), [view, setView] = useState<View>("shown"), [width, setWidth] = useState<Width>(() => (matchMedia("(max-width: 47.99rem)").matches ? "phone" : "desktop")), [opened, setLarge] = useState<{ column: number; round: number } | null>(null), [shares, setShares] = useState<Run | null>(null), [together, setTogether] = useState(false), [scrolls] = useState(createTogether), row = useRef<HTMLDivElement>(null)
  useNoGround()
  useEffect(() => { scrolls.turn(together) }, [scrolls, together])
  const whos = useMemo<Who[]>(() => whosOf(run, models ?? []), [models, run.order, run.hidden, run.columns])
  // the large one is kept by its column, as the columns may be mixed anew
  const large = opened && { place: run.order.indexOf(opened.column), round: opened.round }, see = (at: At) => setLarge({ column: compare.get().run!.order[at.place], round: at.round })
  const over = run.sides.every((s) => isOver(s.state)), n = run.order.length, times = run.times, scale = scaleOf(run), [chosen, setRound] = useState<"all" | number>(() => (matchMedia("(max-width: 47.99rem)").matches ? 0 : "all")), round = times === 1 ? 0 : chosen
  // kept as they are while it goes on, so that only a column with news is drawn anew
  const acts = useMemo(() => ({ stop: (place: number, round?: number) => tried(compare.stop(place, round)), again: (place: number, round?: number) => tried(compare.again(place, round)), mend: (place: number, round: number, said: string) => compare.mend(place, round, said), large: (place: number, round: number) => see({ place, round }) }), [])
  // the others make room while one is dragged; the columns themselves hear of it when it is let go
  const line = useArrange(row, run.order, compare.arrange)
  const cell = (column: number, r: number, className: string) => {
    const place = run.order.indexOf(column), k = sideAt(run, place, r), at = line.at(column), last = at === n - 1
    return <div key={run.sides[k].n} data-item={column} style={{ order: round === "all" ? (r + 1) * n + at : at }} className={cn(className, HELD, round === "all" ? last && r === times - 1 && CORNER : last && (n === 5 ? [LONE, FREE] : [n === 3 && LONE, CORNER]))}><Column kind={run.kind} title={run.title} side={run.sides[k]} who={whos[place]} round={r} retries={run.retries} scale={scale} speeds={run.way === "measured" ? run.speeds[run.order[place]] : undefined} bare={round === "all"} view={view} width={width} onStop={acts.stop} onAgain={acts.again} onMend={acts.mend} onLarge={acts.large} /></div>
  }
  const scrolling = run.kind === "text" || view === "code"
  // the history shows them small: which they are is noted once it is over
  useEffect(() => { if (over && run.kind !== "text") void remember(run.id, run.sides.map((_, k) => run.sides[sideAt(run, k % n, Math.floor(k / n))]).map((s) => { const code = codeOf(withFile(s).text, run.kind, false); return code ? keyOf(code, run.kind, width) : null })) }, [over, n, run.id, run.kind, run.order, run.sides, width])
  return (
    <>
      <div className="flex shrink-0 flex-wrap items-center gap-x-3 gap-y-2">
        <Course run={run} onSetting={onSetting} />
        {run.way === "measured" ? <Alone run={run} /> : null}
        {times > 1 ? <Segmented<string> label="Which answers" value={String(round)} onChange={(v) => setRound(v === "all" ? v : Number(v))} options={[...Array.from({ length: times }, (_, i) => ({ value: String(i), label: i ? String(i + 1) : "Answer 1" })), { value: "all", label: "All" }]} /> : null}
        {scrolling ? <label className="flex items-center gap-2 text-sm text-fg-2"><Switch label="Scroll together" checked={together} onCheckedChange={setTogether} />Scroll together</label> : null}
        {run.kind === "text" ? null : <ViewChoice kind={run.kind} value={view} onChange={setView} />}
        {run.kind === "html" && view === "shown" ? <WidthChoice value={width} onChange={setWidth} /> : null}
        <Button size="sm" className="ml-auto" aria-pressed={run.hidden} onClick={() => compare.hide(!run.hidden)}>{run.hidden ? <><IconEye />Show names</> : <><IconEyeOff />Hide names</>}</Button>
        {over ? <Button size="sm" onClick={() => setShares(run)}><IconPhotoShare />Share your comparison</Button> : null}
      </div>
      {run.keywords ? <dl aria-label="Test keywords" className="flex shrink-0 flex-wrap gap-x-5 gap-y-0.5 text-sm">{run.keywords.map((words, r) => (round === "all" || round === r ? <div key={r} className="flex min-w-0 gap-1.5"><dt className="shrink-0 text-fg-3">{times > 1 ? `Test keywords ${r + 1}:` : "Test keywords:"}</dt><dd className="text-fg-2">{words.join(", ")}</dd></div> : null))}</dl> : null}
      <Together value={scrolls}>
      <Covered value={!!large || !!shares}>
      <div className="flex min-h-0 flex-1 gap-3">
        {round === "all" ? (
          <div className="min-h-0 min-w-0 flex-1 overflow-auto overscroll-contain">
            <div ref={row} {...line.hold} className="grid min-h-full gap-3 [reading-flow:grid-order]" style={{ gridTemplateColumns: `repeat(${n}, minmax(${run.kind === "html" && width === "desktop" ? 21 : 18}rem, 1fr))`, gridTemplateRows: `auto repeat(${times}, minmax(20rem, 1fr))` }}>
              {line.laid.map((column) => ({ column, place: run.order.indexOf(column) })).map(({ column, place }) => <div key={column} data-item={column} style={{ order: line.at(column) }} className="sticky top-0 z-10 min-w-0 data-[held]:z-30 data-[held]:shadow-float"><Head kind={run.kind} who={whos[place]} scale={scale} speeds={run.way === "measured" ? run.speeds[column] : undefined} sides={Array.from({ length: times }, (_, r) => run.sides[sideAt(run, place, r)])} onStop={acts.stop} onAgain={acts.again} /></div>)}
              {Array.from({ length: times }, (_, r) => line.laid.map((column) => cell(column, r, "min-h-0 min-w-0")))}
            </div>
          </div>
        ) : (
          <div className="flex min-h-0 min-w-0 flex-1 flex-col gap-3">
            <Dots run={run} whos={whos} row={row} />
            <div className="@container min-h-0 flex-1 overflow-y-auto @max-2xl:overflow-hidden">
              <div ref={row} {...line.hold} className={cn("grid gap-3 max-md:flex max-md:h-full max-md:snap-x max-md:snap-mandatory max-md:overflow-x-auto max-md:[scrollbar-width:none] md:min-h-full", n === 4 && run.kind === "html" && width === "desktop" ? "md:auto-rows-[minmax(clamp(20rem,calc(25cqw+9.5rem),32rem),1fr)]" : "md:auto-rows-[minmax(20rem,1fr)]", "[reading-flow:flex-visual] md:[reading-flow:grid-order]", GRID[n])}>
                {line.laid.map((column) => cell(column, round, "min-h-0 min-w-0 max-md:w-full max-md:shrink-0 max-md:snap-center"))}
                {n === 5 ? <AddAlias run={run} trigger={<button type="button" className={cn(PLACE, "order-last hidden @5xl:grid")}><IconPlus aria-hidden="true" />Add alias</button>} /> : null}
              </div>
            </div>
          </div>
        )}
        {n < 4 ? <AddAlias run={run} trigger={<button type="button" className={cn(PLACE, "w-16 shrink-0 max-xl:hidden")}><IconPlus aria-hidden="true" />Add alias</button>} /> : null}
      </div>
      </Covered>
      </Together>
      {line.said}
      {/* as it was when it was opened: an alias that comes meanwhile is not in it */}
      {shares ? <Share run={shares} width={width} onArrange={(order) => { if (run.id === shares.id) compare.arrange(order) }} onClose={() => setShares(null)} /> : null}
      {large === null ? null : <Large key={run.hidden ? run.order.join() : n} run={run} whos={whos} at={large} onAt={see} view={view} onView={setView} width={width} onWidth={setWidth} onMend={acts.mend} onClose={() => setLarge(null)} />}
    </>
  )
}
/** That the speed is measured, on what, and what the number depends on. */
function Alone({ run }: { run: Run }) {
  const { measured: m } = run
  return (
    <Pop className="grid w-84 gap-2.5 p-3.5 text-sm text-pretty" trigger={<Button size="sm" variant="ghost" className={cn(m?.mixed && "text-warn")}>{isOpen(run.state) ? "Measures speed" : "Speed measured"}</Button>}>
      {m ? <div><p className="font-medium">Measured on</p><p className="mt-0.5 text-fg-2">{measuredOn(m)}</p></div> : null}
      {m?.mixed ? <p className="text-warn">This changed in between, so the answers are not measured alike.</p> : null}
      <p className="text-fg-2">Tokens a second while the first try of an answer is written, with nothing else at the engine. Reading the prompt, waiting and retries are not in it.</p>
      <p className="text-fg-3">Longer answers, code and thinking change it, and the first answer of an alias may be slower than its next. The median of three answers says more than one.</p>
    </Pop>
  )
}
/** On a phone one column fills the screen: who else there is, and which one it is now. Dragged sideways, or with the arrow keys, they change their order; a finger that goes up or down scrolls the page as ever. */
function Dots({ run, whos, row }: { run: Run; whos: Who[]; row: RefObject<HTMLDivElement | null> }) {
  const [at, setAt] = useState(0), box = useRef<HTMLDivElement>(null)
  const go = (column: number, behavior: ScrollBehavior) => row.current?.querySelector(`:scope > [data-item="${column}"]`)?.scrollIntoView({ inline: "center", block: "nearest", behavior })
  // the one that is looked at stays in sight, wherever it goes
  const line = useArrange(box, run.order, (next) => { const column = run.order[at]; compare.arrange(next); requestAnimationFrame(() => go(column, "instant")) })
  useEffect(() => {
    const el = row.current!, seen = () => setAt(Math.round(el.scrollLeft / Math.max(1, el.clientWidth)))
    el.addEventListener("scroll", seen, { passive: true })
    return () => el.removeEventListener("scroll", seen)
  }, [row])
  return (
    <div ref={box} {...line.hold} role="group" aria-label="Columns" className="flex shrink-0 gap-1 md:hidden">
      {line.laid.map((column) => ({ column, i: run.order.indexOf(column) })).map(({ column, i }) => { const w = whos[i], level = levelBeside(w, whos); return (
        <button key={column} data-item={column} data-grip="" type="button" title="Drag it to another place, or use the left and right arrow keys" aria-label={nameOf(w)} aria-pressed={i === at} onClick={() => go(column, "smooth")} style={{ order: line.at(column) }}
          className={cn("flex h-9 min-w-0 flex-1 touch-pan-y items-center justify-center border-b-2 bg-bg text-sm font-semibold select-none [-webkit-touch-callout:none] data-[held]:z-10 data-[held]:shadow-float", i === at ? "border-ember" : "border-line text-fg-3")}><IconGripVertical aria-hidden="true" className="-ml-1 size-3.5 shrink-0 text-fg-3" />{w.hidden ? w.name : <Avatar look={w.look} size={22} className="shrink-0" />}{level ? <span className="truncate pl-1 text-xs font-medium">{level}</span> : null}</button>
      ) })}
      {line.said}
    </div>
  )
}

/** Before there is anything to see: prompts to begin with, what runs and waits, and the last ones. */
function Welcome({ onAll }: { onAll(): void }) {
  const kind = useCompare((s) => s.kind), Icon = KIND_ICON[kind], queue = useCompare((s) => s.queue), rows = useCompare((s) => s.rows), busy = !!queue && (!!queue.running || !!queue.waiting.length || queue.paused), last = (rows ?? []).filter((r) => !isOpen(r.state)).slice(0, 6)
  return (
    <div className="flex min-h-0 flex-1 flex-col gap-3 overflow-y-auto">
      <ul key={kind} aria-label="Prompts to begin with" className="stagger grid shrink-0 gap-3 sm:grid-cols-2 xl:grid-cols-4">
        {EXAMPLES[kind].map((e) => (
          <li key={e.title}>
            <button type="button" onClick={() => { compare.write(e.prompt); document.querySelector<HTMLElement>("textarea[aria-label=Prompt]")?.focus() }} className="group flex h-full w-full flex-col gap-1 hud px-4 py-3.5 text-left transition-colors hover:bg-hover">
              <span className="flex items-center gap-2 font-medium"><Icon aria-hidden="true" className="size-4 text-fg-3 transition-colors group-hover:text-fg" />{e.title}</span>
              <span className="text-sm text-fg-3">{e.about}</span>
              <span className="mt-1 line-clamp-2 text-sm text-pretty text-fg-2">{e.prompt}</span>
            </button>
          </li>
        ))}
      </ul>
      {busy || last.length ? (
        <div className={cn("grid items-start gap-3", busy && last.length > 0 && "xl:grid-cols-2")}>
          {busy ? <Panel title="Queue"><QueueList /></Panel> : null}
          {last.length ? <Panel title="Last comparisons" actions={<Button size="sm" variant="ghost" onClick={onAll}>All of them</Button>}><ul className="flex flex-col gap-0.5">{last.map((r) => <Line key={r.id} row={r} />)}</ul></Panel> : null}
        </div>
      ) : null}
    </div>
  )
}
