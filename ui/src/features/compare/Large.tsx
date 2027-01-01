// One output with the whole window; the arrow keys go through all of them, left and right to the other aliases, up and down to the other answers of the same one. Only the page that is looked at runs; a text or code that was looked at stays as it was left.
import { useState, type KeyboardEvent } from "react"
import { IconChevronDown, IconChevronLeft, IconChevronRight, IconChevronUp, IconCopy, IconDownload, IconX, IconZoomIn, IconZoomOut } from "@tabler/icons-react"
import { cn } from "cn"
import { Dialog } from "radix-ui"

import { Comes } from "@/components/motion/comes"
import { IconButton } from "@/components/ui/button"
import { Scrim } from "@/components/ui/overlay"
import { int } from "@/lib/format"
import { copy } from "@/features/chat/copy"
import type { Width } from "@/features/chat/live-page"
import { atTry, codeOf, isOver, letter, rateSaid, sideAt, withFile, type Run } from "./domain"
import { Doing, Name, save, Verdict, type Who } from "./Column"
import { Output, type View } from "./Output"
import { ViewChoice, WidthChoice } from "./choices"
import { Strip } from "./Thumbs"

/** A column and which of its answers. */
export interface At { place: number; round: number }
const ZOOMS = [1, 1.5, 2, 3, 4, 6, 8]

export function Large({ run, whos, at, onAt, view, onView, width, onWidth, onMend, onClose }: { run: Run; whos: Who[]; at: At; onAt(at: At): void; view: View; onView(v: View): void; width: Width; onWidth(w: Width): void; onMend(place: number, round: number, said: string): Promise<void>; onClose(): void }) {
  const [been, setBeen] = useState<At[]>([at]), [zoom, setZoom] = useState(0), [looks, setLooks] = useState<Record<number, number>>({}), n = run.order.length, times = run.times, side = run.sides[sideAt(run, at.place, at.round)]
  const go = (x: number, y: number) => {
    const next = { place: (at.place + x + n) % n, round: (at.round + y + times) % times }
    setBeen((b) => (b.some((a) => a.place === next.place && a.round === next.round) ? b : [...b, next]))
    onAt(next)
  }
  const keys = (e: KeyboardEvent) => {
    if (e.altKey || e.ctrlKey || e.metaKey) return
    if (e.key === "ArrowRight" || e.key === "ArrowLeft") { e.preventDefault(); go(e.key === "ArrowRight" ? 1 : -1, 0) }
    if (times > 1 && (e.key === "ArrowDown" || e.key === "ArrowUp")) { e.preventDefault(); go(0, e.key === "ArrowDown" ? 1 : -1) }
  }
  if (!side) return null
  const sees = (k: number) => Math.min(looks[k] ?? Infinity, run.sides[k].earlier.length), here = sideAt(run, at.place, at.round), seen = atTry(side, sees(here))
  const code = run.kind === "text" ? side.text : codeOf(withFile(seen).text, run.kind, !isOver(side.state)) || seen.text
  return (
    <Dialog.Root open onOpenChange={(o) => { if (!o) onClose() }}>
      <Dialog.Portal>
        <Scrim />
        <Dialog.Content aria-describedby={undefined} onKeyDown={keys} onOpenAutoFocus={(e) => { e.preventDefault(); (e.currentTarget as HTMLElement).focus() }} className="fixed inset-0 z-50 flex flex-col hud hud-solid shadow-float outline-none sm:inset-3">
          <Comes kind="dialog" />
          <header className="flex min-h-13 flex-wrap items-center gap-x-3 gap-y-1.5 border-b border-line px-3 py-1.5">
            <Dialog.Title asChild><h2 className="flex min-w-0 items-center"><Name who={whos[at.place]} /></h2></Dialog.Title>
            <Doing side={side} hidden={run.hidden} retries={run.retries} />
            {whos[at.place].on ? <span className="text-sm text-fg-2 max-md:hidden">Written by {whos[at.place].on}</span> : null}
            {run.hidden || side.figures.tokens === undefined ? null : <span className="num text-sm text-fg-2 max-md:hidden">{side.speed?.rate == null ? null : <span className="mr-2.5 font-semibold text-fg">{rateSaid(side.speed.rate)}</span>}{int(side.figures.tokens)} tokens{side.figures.thought ? <span className="text-fg-3">, {int(side.figures.thought)} of them thinking</span> : null}{side.figures.prompt === undefined ? null : <span className="text-fg-3">, prompt {int(side.figures.prompt)}</span>}{side.cut ? <span className="text-warn">, cut at the limit</span> : null}</span>}
            <div className="ml-auto flex flex-wrap items-center gap-1.5">
              {run.kind === "text" ? null : <ViewChoice kind={run.kind} value={view} onChange={onView} />}
              {run.kind === "html" && view === "shown" ? <WidthChoice value={width} onChange={onWidth} /> : null}
              {run.kind === "svg" && view === "shown" ? (
                <span className="flex items-center"><IconButton label="Smaller" size="sm" disabled={!zoom} onClick={() => setZoom(zoom - 1)}><IconZoomOut /></IconButton><span className="num w-11 text-center text-sm text-fg-2">{ZOOMS[zoom] * 100}%</span><IconButton label="Larger" size="sm" disabled={zoom === ZOOMS.length - 1} onClick={() => setZoom(zoom + 1)}><IconZoomIn /></IconButton></span>
              ) : null}
              <IconButton label={run.kind === "text" ? "Copy text" : "Copy code"} size="sm" onClick={() => void copy(code)}><IconCopy /></IconButton>
              <IconButton label="Download" size="sm" disabled={!withFile(seen).text.trim()} onClick={() => save(seen, run.kind, run.title, whos[at.place], at.round)}><IconDownload /></IconButton>
              {times > 1 ? <span className="flex items-center"><IconButton label="The answer before (up arrow)" size="sm" onClick={() => go(0, -1)}><IconChevronUp /></IconButton><span className="num text-sm text-fg-2" aria-live="polite">Answer {at.round + 1} of {times}</span><IconButton label="The next answer (down arrow)" size="sm" onClick={() => go(0, 1)}><IconChevronDown /></IconButton></span> : null}
              <span className="flex items-center"><IconButton label="The one before (left arrow)" size="sm" onClick={() => go(-1, 0)}><IconChevronLeft /></IconButton><span className="num text-sm text-fg-2" aria-live="polite">{at.place + 1} of {n}</span><IconButton label="The next one (right arrow)" size="sm" onClick={() => go(1, 0)}><IconChevronRight /></IconButton></span>
              <Dialog.Close asChild><IconButton label="Close" size="sm"><IconX /></IconButton></Dialog.Close>
            </div>
          </header>
          <div className="relative min-h-0 flex-1">
            {been.map((p) => {
              const k = sideAt(run, p.place, p.round), s = run.sides[k], on = p.place === at.place && p.round === at.round
              return s ? <div key={k} aria-hidden={!on || undefined} className={cn("absolute inset-0", !on && "invisible")}><Output kind={run.kind} side={atTry(s, sees(k))} view={view} width={width} title={`Output ${letter(p.place)}${p.round ? `, answer ${p.round + 1}` : ""}, large`} zoom={ZOOMS[zoom]} roomy runs={on} /></div> : null
            })}
          </div>
          {run.kind === "text" || n < 2 ? null : <Strip run={run} width={width} round={at.round} place={at.place} onPlace={(p) => go(p - at.place, 0)} />}
          {run.kind === "text" ? null : <Verdict key={here} side={side} at={sees(here)} kind={run.kind} hidden={run.hidden} onMend={(said) => onMend(at.place, at.round, said)} onAt={(k) => setLooks((l) => { const { [here]: _, ...rest } = l; return k === side.earlier.length ? rest : { ...rest, [here]: k } })} />}
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  )
}
