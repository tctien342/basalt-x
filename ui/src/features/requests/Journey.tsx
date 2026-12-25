import { cn } from "cn"

import type { SlotRow } from "@/api/types"
import { Progress } from "@/components/motion"
import { duration, int, isNum, percent } from "@/lib/format"
import { journey, spans, type Rec, type Seen, type Stage } from "./model"

const LOOK: Record<Stage["key"], { name: string; now: string; bar: string; text: string }> = {
  waiting: { name: "Waited", now: "Waiting", bar: "bg-fg-3", text: "text-fg" },
  reading: { name: "Read", now: "Reading", bar: "bg-read", text: "text-read" },
  thinking: { name: "Thought", now: "Thinking", bar: "bg-ember/60", text: "text-ember" },
  writing: { name: "Wrote", now: "Writing", bar: "bg-ember", text: "text-ember" },
}

function detail(s: Stage): string {
  if (s.state === "next") return ""
  if (s.state === "none") return "nothing"
  if (s.part !== null) return `${percent(s.part, 1)} of the prompt`
  return [s.tokens !== null ? `${int(s.tokens)} tokens` : "", isNum(s.seconds) ? `${s.upTo ? "up to " : ""}${duration(s.seconds)}` : ""].filter(Boolean).join(", ")
}

/** A request on its way: waiting, reading, thinking, writing. The bar of the stage it is at moves. */
export function Journey({ r, slot, seen, now }: { r: Rec; slot?: SlotRow; seen?: Seen; now: number }) {
  return (
    <ol aria-label="Stages" className="mt-3 grid grid-cols-4 gap-x-1.5">
      {journey(r, slot, now, seen).map((s) => {
        const look = LOOK[s.key], on = s.state === "now"
        return (
          <li key={s.key} aria-current={on ? "step" : undefined} className="min-w-0">
            <div aria-hidden="true"><Progress label={look.name} live={on} value={s.state === "done" ? 1 : on ? s.part : 0} className={look.bar} /></div>
            <p className={cn("mt-1.5 flex items-center gap-1.5 text-sm font-medium transition-colors", on ? look.text : s.state === "done" ? "text-fg-2" : "text-fg-3")}>{on || s.state === "next" ? look.now : look.name}</p>
            <p className="num min-h-5 text-sm text-pretty text-fg-3">{detail(s)}</p>
          </li>
        )
      })}
    </ol>
  )
}

/** Where a request's time went, as one thin line: waiting, reading, answering. */
export function Spans({ r, slot, now }: { r: Rec; slot?: SlotRow; now: number }) {
  return (
    <span aria-hidden="true" className="mt-1.5 flex h-0.5 gap-px overflow-hidden rounded-full bg-raised">
      {spans(r, slot, now).map(([key, seconds]) => <i key={key} className={cn("min-w-0.5 basis-0 transition-[flex-grow] duration-500", LOOK[key].bar)} style={{ flexGrow: seconds }} />)}
    </span>
  )
}
