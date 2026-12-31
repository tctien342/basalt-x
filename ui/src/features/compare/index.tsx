// Comparison: one prompt, several aliases, their outputs beside each other.
import { useEffect, useMemo, useRef, useState, type RefObject } from "react"
import { IconEye, IconEyeOff, IconHistory, IconPhotoShare, IconPlus } from "@tabler/icons-react"
import { cn } from "cn"

import { Page } from "@/app/page"
import { Avatar } from "@/components/avatar"
import { Button } from "@/components/ui/button"
import { Switch } from "@/components/ui/fields"
import { Segmented } from "@/components/ui/segmented"
import { baseOf, modelLooks } from "@/features/chat/store"
import type { Width } from "@/features/chat/live-view"
import { lookOf } from "@/lib/avatar"
import { aliasName } from "@/lib/format"
import { KIND_ICON, ViewChoice, WidthChoice } from "./choices"
import { Column, Head, type Who } from "./Column"
import { Composer, Strip } from "./Composer"
import { EXAMPLES, isOver, letter, levelName, sideAt, timesOf, type Run } from "./domain"
import { Large, type At } from "./Large"
import { createTogether, Together, type View } from "./Output"
import { Runs } from "./Runs"
import { Share } from "./poster/Share"
import { compare, useCompare } from "./store"

export default function ComparePage() {
  const run = useCompare((s) => s.runs.find((r) => r.id === s.shown)), many = useCompare((s) => s.runs.length), [list, setList] = useState(false), [asks, setAsks] = useState(false)
  useEffect(() => { void compare.open() }, [])
  return (
    <Page fill title="Comparison" note={run ? null : "One prompt, several aliases, side by side"} className="flex flex-col gap-3"
      actions={<>{run ? <Button variant="ghost" onClick={() => compare.show("")}><IconPlus /><span className="max-sm:sr-only">New</span></Button> : null}<Button variant="ghost" onClick={() => setList(true)}><IconHistory /><span className="max-sm:sr-only">Last runs</span>{many ? <span className="num text-fg-3">{many}</span> : null}</Button></>}>
      {run && !asks ? <Strip run={run} onOpen={() => { if (!compare.get().prompt.trim()) compare.write(run.prompt); setAsks(true) }} /> : <Composer small={!!run} onRun={() => setAsks(false)} />}
      {run ? <Results key={run.id} run={run} /> : <Welcome />}
      <Runs open={list} onOpenChange={setList} />
    </Page>
  )
}

/** Side by side while each stays readable; the grid asks for the room it has, not for the window. */
const GRID: Record<number, string> = {
  2: "@2xl:grid-cols-2", 3: "@2xl:grid-cols-2 @5xl:grid-cols-3 @max-5xl:[&>:last-child]:col-span-full", 4: "@2xl:grid-cols-2 @min-[96rem]:grid-cols-4",
  5: "@2xl:grid-cols-2 @5xl:grid-cols-3 @max-5xl:[&>:last-child]:col-span-full", 6: "@2xl:grid-cols-2 @5xl:grid-cols-3",
}

function Results({ run }: { run: Run }) {
  const models = useCompare((s) => s.models), busy = useCompare((s) => s.busy), [view, setView] = useState<View>("shown"), [width, setWidth] = useState<Width>(() => (matchMedia("(max-width: 47.99rem)").matches ? "phone" : "desktop")), [large, setLarge] = useState<At | null>(null), [shares, setShares] = useState(false), [together, setTogether] = useState(false), [scrolls] = useState(createTogether), row = useRef<HTMLDivElement>(null)
  useEffect(() => { scrolls.turn(together) }, [scrolls, together])
  const whos = useMemo<Who[]>(() => {
    const looks = modelLooks(models ?? []), base = baseOf(models ?? [])
    return run.order.map((at, place) => run.hidden ? { name: letter(place), level: "", hidden: true, place } : { name: aliasName(run.sides[at].model, base), look: lookOf(looks, run.sides[at].model), level: run.sides[at].effort ? levelName(run.sides[at].effort) : "", hidden: false, place })
  }, [models, run.order, run.hidden, run.sides])
  const over = run.sides.filter((s) => isOver(s.state)).length, n = run.order.length, times = timesOf(run), all = run.sides.length, id = run.id, [chosen, setRound] = useState<"all" | number>(() => (matchMedia("(max-width: 47.99rem)").matches ? 0 : "all")), round = times === 1 ? 0 : chosen
  // kept as they are while the run goes on, so that only a column with news is drawn anew
  const acts = useMemo(() => ({ stop: (place: number, round?: number) => compare.stop(place, round), again: (place: number, round?: number) => compare.again(id, place, round), large: (place: number, round: number) => setLarge({ place, round }) }), [id])
  const cell = (place: number, r: number, className: string) => {
    const k = sideAt(run, place, r)
    return <div key={k} className={className}><Column kind={run.kind} side={run.sides[k]} who={whos[place]} round={r} bare={round === "all"} view={view} width={width} locked={!!busy && busy !== id} onStop={acts.stop} onAgain={acts.again} onLarge={acts.large} /></div>
  }
  const scrolling = run.kind === "text" || view === "code"
  return (
    <>
      <div className="flex shrink-0 flex-wrap items-center gap-x-3 gap-y-2">
        <p className="min-w-0 flex-1 text-sm whitespace-nowrap text-fg-2 max-sm:sr-only"><span className="num">{over < all ? `${over} of ${all} done` : "All done"}</span></p>
        {times > 1 ? <Segmented<string> label="Which answers" value={String(round)} onChange={(v) => setRound(v === "all" ? v : Number(v))} options={[...Array.from({ length: times }, (_, i) => ({ value: String(i), label: i ? String(i + 1) : "Answer 1" })), { value: "all", label: "All" }]} /> : null}
        {scrolling ? <label className="flex items-center gap-2 text-sm text-fg-2"><Switch label="Scroll together" checked={together} onCheckedChange={setTogether} />Scroll together</label> : null}
        {run.kind === "text" ? null : <ViewChoice kind={run.kind} value={view} onChange={setView} />}
        {run.kind === "html" && view === "shown" ? <WidthChoice value={width} onChange={setWidth} /> : null}
        <Button size="sm" className="ml-auto" aria-pressed={run.hidden} onClick={() => compare.hide(id, !run.hidden)}>{run.hidden ? <><IconEye />Show names</> : <><IconEyeOff />Hide names</>}</Button>
        {over === all ? <Button size="sm" onClick={() => setShares(true)}><IconPhotoShare />Share your comparison</Button> : null}
      </div>
      <Together value={scrolls}>
        {round === "all" ? (
          <div className="min-h-0 flex-1 overflow-auto overscroll-contain">
            <div className="grid min-h-full gap-3" style={{ gridTemplateColumns: `repeat(${n}, minmax(${run.kind === "html" && width === "desktop" ? 21 : 18}rem, 1fr))`, gridTemplateRows: `auto repeat(${times}, minmax(20rem, 1fr))` }}>
              {whos.map((w, place) => <div key={run.order[place]} className="sticky top-0 z-10 min-w-0"><Head kind={run.kind} who={w} sides={Array.from({ length: times }, (_, r) => run.sides[sideAt(run, place, r)])} locked={!!busy && busy !== id} onStop={acts.stop} onAgain={acts.again} /></div>)}
              {Array.from({ length: times }, (_, r) => run.order.map((_, place) => cell(place, r, "min-h-0 min-w-0")))}
            </div>
          </div>
        ) : (
          <>
            <Dots run={run} whos={whos} row={row} />
            <div className="@container min-h-0 flex-1 overflow-y-auto @max-2xl:overflow-hidden">
              <div ref={row} className={cn("grid gap-3 max-md:flex max-md:h-full max-md:snap-x max-md:snap-mandatory max-md:overflow-x-auto max-md:[scrollbar-width:none] md:min-h-full md:auto-rows-[minmax(20rem,1fr)]", GRID[n])}>
                {run.order.map((_, place) => cell(place, round, "min-h-0 min-w-0 max-md:w-full max-md:shrink-0 max-md:snap-center"))}
              </div>
            </div>
          </>
        )}
      </Together>
      {shares ? <Share run={run} whos={whos} width={width} onClose={() => setShares(false)} /> : null}
      {large === null ? null : <Large run={run} whos={whos} at={large} onAt={setLarge} view={view} onView={setView} width={width} onWidth={setWidth} onClose={() => setLarge(null)} />}
    </>
  )
}
/** On a phone one column fills the screen: who else there is, and which one it is now. */
function Dots({ run, whos, row }: { run: Run; whos: Who[]; row: RefObject<HTMLDivElement | null> }) {
  const [at, setAt] = useState(0)
  useEffect(() => {
    const el = row.current!, seen = () => setAt(Math.round(el.scrollLeft / Math.max(1, el.clientWidth)))
    el.addEventListener("scroll", seen, { passive: true })
    return () => el.removeEventListener("scroll", seen)
  }, [row])
  return (
    <div role="group" aria-label="Columns" className="flex shrink-0 gap-1 md:hidden">
      {whos.map((w, i) => (
        <button key={run.order[i]} type="button" aria-label={w.hidden ? `Alias ${w.name}` : w.name} aria-pressed={i === at} onClick={() => row.current?.children[i]?.scrollIntoView({ inline: "center", block: "nearest", behavior: "smooth" })}
          className={cn("grid h-9 flex-1 place-items-center border-b-2 text-sm font-semibold", i === at ? "border-ember" : "border-line text-fg-3")}>{w.hidden ? w.name : <Avatar look={w.look} size={22} />}</button>
      ))}
    </div>
  )
}

/** The empty page: the chosen aliases stand ready, and prompts to begin with. */
function Welcome() {
  const kind = useCompare((s) => s.kind), picks = useCompare((s) => s.picks), models = useCompare((s) => s.models), looks = modelLooks(models ?? []), base = baseOf(models ?? []), Icon = KIND_ICON[kind]
  return (
    <div className="flex min-h-0 flex-1 flex-col gap-3 overflow-y-auto">
      <ul key={kind} aria-label="Prompts to begin with" className="stagger grid shrink-0 gap-3 sm:grid-cols-2 xl:grid-cols-4">
        {EXAMPLES[kind].map((e) => (
          <li key={e.title}>
            <button type="button" onClick={() => { compare.write(e.prompt); document.querySelector<HTMLElement>("textarea[aria-label=Prompt]")?.focus() }} className="group flex h-full w-full flex-col gap-1 hud px-4 py-3.5 text-left transition-colors hover:bg-hover">
              <span className="flex items-center gap-2 font-medium"><Icon aria-hidden="true" className="size-4 text-fg-3 transition-colors group-hover:text-fg" />{e.title}</span>
              <span className="text-sm text-fg-3">{e.about}</span>
              <span className="mt-1 line-clamp-3 text-sm text-pretty text-fg-2">{e.prompt}</span>
            </button>
          </li>
        ))}
      </ul>
      <div aria-hidden="true" className="flex min-h-44 flex-1 gap-3 [mask-image:linear-gradient(#000_30%,transparent)] max-md:hidden">
        {picks.map((p, i) => (
          <div key={i} className="flex min-w-0 flex-1 flex-col hud">
            <p className="flex h-12 items-center gap-2 border-b border-line px-3 text-fg-2"><Avatar look={lookOf(looks, p.model)} size={26} /><span className="truncate font-medium">{aliasName(p.model, base)}</span></p>
            <div className="grid gap-2.5 p-4">{[92, 100, 71, 0, 96, 84, 100, 48].map((w, k) => <i key={k} className="h-2 rounded-full bg-raised" style={{ width: `${Math.max(0, w - ((i * 13 + k * 7) % 22))}%` }} />)}</div>
          </div>
        ))}
      </div>
    </div>
  )
}
