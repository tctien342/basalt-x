/** What the chosen context size means, drawn: the window with the model's positions in it, and for Infinity how old messages fold. The words beside it say the same. */
import { useEffect, useRef, useState, type CSSProperties } from "react"
import { cn } from "cn"

import { tokens } from "@/lib/format"
import { budgetsOf, cellsName, cellsOf, EXAMPLE_FIXED, LANES, NATIVE, type Context, type LaneId } from "./context"

const WHOLE = 1048576, MARK = 32768, MARKS = Array.from({ length: NATIVE / MARK + 1 }, (_, i) => i)
const place = (left: number, width: number): CSSProperties => ({ left: `${left}%`, width: `${width}%` })

/** A bar as long as the window, on a scale of 1M. The marks are the model's own positions; stretched, they lie farther apart. */
function Window({ c }: { c: Context }) {
  const cells = cellsOf(c), stretch = c.rope || 1
  return (
    <div aria-hidden="true" className="num text-sm text-fg-3">
      <div className="relative h-8 overflow-clip rounded-md bg-raised">
        <div data-part="window" className="absolute inset-0 origin-left bg-fg-3 opacity-35 transition-transform duration-700 ease-(--ease-out)" style={{ transform: `scaleX(${cells / WHOLE})` }} />
        {MARKS.map((i) => {
          const at = i * MARK * stretch
          return <div key={i} data-part="mark" className={cn("absolute inset-0 transition-[transform,opacity] duration-700 ease-(--ease-out)", at > cells && "opacity-0")} style={{ transform: `translateX(${(100 * at) / WHOLE}%)` }}><i className={cn("absolute bottom-0 left-0 w-px bg-fg", i % 4 ? "h-3" : "h-5")} /></div>
        })}
      </div>
      <div className="relative mt-1 h-5">
        {[0, 262144, 524288, WHOLE].map((n) => <span key={n} className={cn("absolute", n === WHOLE ? "right-0" : n && "-translate-x-1/2", n === cells && "font-medium text-fg")} style={n === WHOLE ? undefined : { left: `${(100 * n) / WHOLE}%` }}>{n ? cellsName(n) : 0}</span>)}
      </div>
    </div>
  )
}

function windowWords(c: Context): string {
  const cells = cellsOf(c), name = cellsName(cells)
  if (c.rope) return `The marks are the ${cellsName(NATIVE)} positions the model was made for. Stretched ×${c.rope}, they lie ${c.rope === 2 ? "twice" : "four times"} as far apart and reach ${name}.`
  return cells > NATIVE ? `The marks are the positions the model was made for. They end at ${cellsName(NATIVE)}; past that it goes on counting in the same steps.` : "The marks are the positions the model was made for, so all of this is ground it knows."
}

const lines = (color: string): CSSProperties => ({ background: `repeating-linear-gradient(${color} 0 2px, transparent 2px 5px)` })
/** What lies in a lane. The places are parts of its width, so the steps of the animation (motion.css) fit at any size. */
function Inside({ id, color }: { id: LaneId; color: string }) {
  const box = "absolute inset-y-1 rounded-sm", fill = { background: color }
  // six messages: one is written, the oldest leaves, the others move up
  if (id === "tail") return [0, 1, 2, 3, 4, 5].map((i) => <i key={i} className={cn(box, i === 0 ? "fold-leave" : i === 5 ? "fold-write" : "fold-step")} style={{ ...place(i * 16.8, 16), ...lines(color) }} />)
  // two labels of the second level, four of the first: these become the next of the second, and the oldest goes to the archive
  if (id === "flow") return <>
    <i className={cn(box, "fold-old")} style={{ ...place(0, 22), ...fill }} />
    <i className={cn(box, "fold-older")} style={{ ...place(23, 22), ...fill }} />
    <i className={cn(box, "fold-made opacity-0")} style={{ ...place(46, 22), ...fill }} />
    {[0, 1, 2, 3].map((i) => <i key={i} className={cn("absolute inset-y-2 rounded-sm opacity-60", ["fold-label-1", "fold-label-2", "fold-label-3", "fold-label-4"][i])} style={{ ...place(46 + i * 13.5, 12.5), ...fill, "--i": i } as CSSProperties} />)}
  </>
  return [0, 1, 2].map((i) => <i key={i} className={cn(box, id === "facts" && "opacity-60")} style={{ ...place(i * 34, 32), ...fill }} />)
}

function Folding({ base }: { base: number }) {
  const has = budgetsOf(base), most = budgetsOf(524288).tail, box = useRef<HTMLUListElement>(null), [seen, setSeen] = useState(true)
  useEffect(() => {
    if (typeof IntersectionObserver === "undefined" || !box.current) return
    const watch = new IntersectionObserver((list) => setSeen(list[list.length - 1].isIntersecting))
    watch.observe(box.current)
    return () => watch.disconnect()
  }, [])
  return (
    <ul ref={box} data-rest={seen ? undefined : ""} className="grid gap-3">
      {LANES.map((l) => (
        <li key={l.id} className="grid items-start gap-x-5 gap-y-1.5 sm:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
          <div className="min-w-0 text-sm text-pretty text-fg-3">
            <p className="flex items-center gap-2 text-base text-fg"><i aria-hidden="true" className="size-2 shrink-0 rounded-full" style={{ background: l.color }} />{l.name}<span className="num text-fg-2">{tokens(has[l.id])}</span></p>
            <p className="pl-4">{l.about}</p>
          </div>
          <div aria-hidden="true" className="min-w-0 max-sm:pl-4">
            <div className="relative h-7">
              <div data-lane={l.id} className="absolute inset-0 origin-left rounded-md bg-raised transition-transform duration-500 ease-(--ease-out)" style={{ transform: `scaleX(${has[l.id] / most})` }} />
              <div className="absolute inset-y-0 left-0" style={{ width: `${(100 * has[l.id]) / most}%` }}><Inside id={l.id} color={l.color} /></div>
            </div>
            {/* the archive: one line under the labels, however much is in it */}
            {l.id === "flow" ? <div className="relative mt-2 h-0.5 bg-line-strong"><i className="fold-kept absolute inset-0 opacity-0" style={{ background: l.color }} /></div> : null}
          </div>
        </li>
      ))}
    </ul>
  )
}

export function ContextPicture({ c }: { c: Context }) {
  const cells = cellsOf(c), endless = c.size === "infinity"
  return (
    <div className="grid gap-4">
      <div>
        <Window c={c} />
        <p className="mt-1 text-sm text-pretty text-fg-2">{endless ? `The model has ${cellsName(cells)} before it at a time. ` : `The model has up to ${cellsName(cells)} before it: instructions, history, thinking and reply together. A longer request is refused. `}{windowWords(c)}</p>
      </div>
      {endless ? <>
        <Folding base={cells} />
        <p className="text-sm text-pretty text-fg-2">The line under the older work is the archive: the oldest labels go there and take one line, however many they are. The model can still look them up. The rest of the {cellsName(cells)} is for new messages until the next fold, for the reply ({tokens(budgetsOf(cells).out)}) and for the system prompt with its tools, here counted as {tokens(EXAMPLE_FIXED)}.</p>
      </> : null}
    </div>
  )
}
