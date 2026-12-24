/** The training on the Overview: the line at the picture, the loss of a LoRA, the names of a knowledge pack. */
import { Link } from "react-router"
import { cn } from "cn"

import { Status } from "@/components/ui/badge"
import { TimeChart } from "@/components/ui/chart"
import { Legend } from "@/components/ui/meter"
import { Panel } from "@/components/ui/panel"
import { CARD_TEXT, computes, curve, MEMORISED, stateWord, type JobDetail, type Names, type NightWindow } from "@/features/train/domain"
import { int, isNum, NONE } from "@/lib/format"
import type { Show } from "@/scene/feed"
import { goesOn, range, smooth } from "./readings"

/** The words to the picture: what is trained, and what a message to the engine does now. */
export function TrainingLine({ show, night }: { show: Show; night?: NightWindow }) {
  const { job, card, over } = show, { word, tone, live } = stateWord(job.state, job.mode), loading = job.state === "running" && !computes(job.progress)
  const more = over ? job.why && job.state === "failed" ? job.why : "" : card === "engine" ? (job.state === "paused" ? goesOn(night) : "") : card ? CARD_TEXT[card] : ""
  return (
    <div className="grid justify-items-center gap-0.5 px-2 text-center text-sm text-fg-2">
      <p className="flex flex-wrap items-baseline justify-center gap-x-3">
        <Status tone={tone} live={live}>{loading ? "Training starts" : over ? { done: "Training done", failed: "Training failed", stopped: "Training stopped" }[job.state as string] : word}</Status>
        <Link to={`/models/training/${encodeURIComponent(job.id)}`} className="rounded-sm font-medium text-fg underline-offset-3 hover:underline">{job.name}</Link>
      </p>
      {more ? <p className={cn("max-w-120 text-pretty [overflow-wrap:anywhere]", job.state === "failed" ? "text-err" : "text-fg-3")}>{more}</p> : null}
    </div>
  )
}

export function LossPanel({ job, detail, height, className }: { job: Show["job"]; detail?: JobDetail; height: number; className?: string }) {
  const lines = curve(detail?.metrics), known = lines.train.filter(isNum), held = lines.eval.some(isNum), axis = range([...lines.train, ...lines.eval])
  return (
    <Panel title="Loss" note={job.progress?.step ? "Lower is better" : undefined} className={cn("min-h-0", className)} bodyClassName="overflow-hidden"
      actions={known.length > 1 ? <Legend items={[{ label: "Smoothed", className: "bg-ok" }, { label: "Each step", className: "bg-fg-3" }, ...(held ? [{ label: "On held back examples", className: "bg-fg" }] : [])]} /> : null}>
      {known.length > 1 ? (
        <TimeChart label="Loss by training step, on the examples it learns from and on those held back" height={height} area={false} top={axis[1]} base={axis[0]} format={(v) => v.toFixed(2)}
          xLabel={(i) => `step ${int(lines.steps[Math.min(i, lines.steps.length - 1)])}`}
          series={[
            { label: "Each step", values: lines.train, color: "var(--fg-3)", faint: true, connect: true },
            { label: "Smoothed", values: smooth(lines.train), color: "var(--ok)", bold: true },
            ...(held ? [{ label: "Held back", values: lines.eval, color: "var(--fg)", connect: true }] : []),
          ]} />
      ) : <p className="text-sm text-fg-3">The curve begins with the second step.</p>}
    </Panel>
  )
}

/** Every name with its state in words: what the cells of the table in the picture are. Open ones first, the hardest on top. */
export function NamesPanel({ names, count, className }: { names?: Names | null; /** From the same reading as the figure on top. */ count?: Names | null; className?: string }) {
  const each = [...(names?.each ?? [])].sort((a, b) => Number(a.learnt) - Number(b.learnt) || (b.loss ?? 0) - (a.loss ?? 0))
  return (
    <Panel title="Names" note={count ? `${int(count.learnt)} of ${int(count.all)} memorised` : undefined} className={cn("min-h-0", className)} bodyClassName="overflow-y-auto px-0 pt-0 pb-1">
      {each.length ? (
        <ul className="grid grid-cols-[repeat(auto-fill,minmax(11rem,1fr))] text-sm">
          {each.map((n, i) => (
            <li key={`${n.name}${i}`} className="flex items-center gap-2 px-4 py-1">
              <i aria-hidden="true" className={cn("size-2 shrink-0 rounded-xs border border-ok", n.learnt && "bg-ok")} />
              <span className={cn("min-w-0 flex-1 truncate", !n.learnt && "text-fg-2")} title={n.weak ? `${n.name}: a weak name, hard to find in the table` : n.name}>{n.name}</span>
              <span className={cn("num shrink-0", n.learnt ? "text-ok" : "text-fg-3")}>{n.learnt ? "Memorised" : `loss ${isNum(n.loss) ? n.loss.toFixed(2) : NONE}`}</span>
            </li>
          ))}
          <li className="col-span-full px-4 py-1 text-pretty text-fg-3">{MEMORISED}.</li>
        </ul>
      ) : <p className="px-4 pt-1 text-sm text-pretty text-fg-3">{names ? "This trainer only counts its names." : "The names appear once the model is loaded."}</p>}
    </Panel>
  )
}
