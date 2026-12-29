import { useState, type ReactNode } from "react"
import { IconChecks, IconMoon, IconRobot, IconUser } from "@tabler/icons-react"
import { cn } from "cn"

import type { NoteRevision } from "@/api/types"
import { Button } from "@/components/ui/button"
import { ago } from "@/lib/format"
import { useNow } from "@/lib/useNow"
import { changes, dateTime, wordDiff, type Change } from "./model"

const WHO: Record<string, { name: string; icon: ReactNode }> = {
  ui: { name: "you", icon: <IconUser /> }, dream: { name: "the dream", icon: <IconMoon /> }, curator: { name: "the curator", icon: <IconChecks /> }, model: { name: "an agent", icon: <IconRobot /> },
}
export const OPS: Record<string, string> = { add: "Added", edit: "Edited", delete: "Deleted", restore: "Restored", merge: "Merged", move: "Moved", revert: "Reverted", retag: "Retagged", rename: "Renamed", project: "Project changed", describe: "Described", follow: "Followed", data: "Kept as data" }

/** One text turned into another: what went is struck out, what came is underlined. */
function Words({ before, after }: { before: string; after: string }) {
  return (
    <p className="leading-6 break-words whitespace-pre-wrap text-fg-2">
      {wordDiff(before, after).map(({ text, was }, i) => was === "same" ? <span key={i}>{text}</span>
        : was === "gone" ? <del key={i} className="mr-0.5 text-fg-3 decoration-fg-3"><span className="sr-only">Removed: </span>{text}</del>
        : <ins key={i} className="rounded-xs bg-raised text-fg decoration-fg-3 underline-offset-3"><span className="sr-only">Added: </span>{text}</ins>)}
    </p>
  )
}

export function ChangeList({ list }: { list: Change[] }) {
  return (
    <dl className="mt-1.5 grid gap-2 text-sm">
      {list.map((c) => (
        <div key={c.field}>
          <dt className="text-fg-3">{c.field}</dt>
          {c.before && c.after && (c.field === "Text" || c.field === "Title") ? <dd><Words before={c.before} after={c.after} /></dd> : (
            <>
              {c.before ? <dd className="break-words whitespace-pre-wrap text-fg-3 line-through decoration-fg-3/60"><span className="sr-only">Before: </span>{c.before}</dd> : null}
              <dd className="break-words whitespace-pre-wrap text-fg-2"><span className="sr-only">After: </span>{c.after || "(empty)"}</dd>
            </>
          )}
        </div>
      ))}
    </dl>
  )
}

/** Steps on the line before the earlier ones are folded away. */
const SHOWN = 8

/** A note's life as a line, from the day it was written to now. One step is open: the last change, until another is chosen. */
export function Life({ revisions, alias, onRevert }: { revisions: NoteRevision[]; /** The alias of the agent that wrote it. */ alias?: string | null; onRevert(rev: number): void }) {
  const steps = revisions.toReversed(), newest = revisions[0], now = useNow(10)
  const [open, setOpen] = useState<number | null>(newest && newest.op !== "add" ? newest.rev ?? null : null), [all, setAll] = useState(false)
  if (!steps.length) return null
  const line = all || steps.length <= SHOWN ? steps : steps.slice(-SHOWN), step = steps.find((r) => r.rev === open), list = changes(step?.before, step?.after)
  return (
    <section aria-labelledby="life" className="min-w-0">
      <div className="flex min-h-7 items-center justify-between gap-3">
        <h3 id="life" className="font-medium">Its life</h3>
        {line.length < steps.length ? <Button size="sm" variant="ghost" onClick={() => setAll(true)}>Show {steps.length - line.length} earlier</Button> : null}
      </div>
      <ol className="stagger mt-2 grid grid-cols-[repeat(auto-fill,minmax(6.75rem,1fr))] gap-y-3">
        {line.map((r, i) => {
          const who = WHO[r.source ?? ""], on = r.rev === open
          return (
            <li key={r.rev} className="relative min-w-0">
              {i < line.length - 1 ? <i aria-hidden="true" className="absolute top-4 right-0 left-8 h-px bg-fg-3/60" /> : null}
              <button type="button" aria-expanded={on} onClick={() => setOpen(on ? null : r.rev ?? null)} title={dateTime(r.at)} className="group relative block w-full rounded-md pr-2 text-left">
                <span aria-hidden="true" className={cn("flex size-8 items-center justify-center rounded-full border bg-surface transition-colors [&_svg]:size-4", on ? "border-ember text-ember" : "border-fg-3/60 text-fg-2 group-hover:border-fg-2 group-hover:text-fg")}>{who?.icon ?? <IconRobot />}</span>
                <span className="mt-1.5 block text-sm font-medium">{OPS[r.op ?? ""] ?? r.op}</span>
                <span className="block text-sm text-fg-3">by {r.op === "add" && r.source !== "ui" && alias ? alias : who?.name ?? r.source}</span>
                <span className="num block text-sm text-fg-3">{ago(r.at, now)}</span>
              </button>
            </li>
          )
        })}
      </ol>
      {step ? (
        <div key={step.rev} className="arrive mt-3 border-l-2 border-line pl-3">
          <div className="flex items-start gap-3">
            <div className="min-w-0 flex-1">{list.length ? <ChangeList list={list} /> : <p className="mt-1.5 text-sm text-fg-3">None of its words changed.</p>}</div>
            {step.rev ? <Button size="sm" variant="ghost" aria-label={`Revert revision ${step.rev}`} onClick={() => onRevert(step.rev!)}>Revert</Button> : null}
          </div>
        </div>
      ) : null}
    </section>
  )
}
