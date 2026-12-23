/** Rows before and after a block, side by side. What the block left as it was is dim, so that what it did stands out. */
import { cn } from "cn"

import { int } from "@/lib/format"
import type { Passed as Unit, Row } from "./domain"

const say = (v: unknown): string => (typeof v === "string" ? v : JSON.stringify(v, null, 1) ?? "")
const same = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b)

/** `was`: the rows it may have come from. */
function One({ row, was, first }: { row: Row; was?: Row[]; first?: boolean }) {
  const keys = Object.entries(row)
  return (
    <dl className={cn("flex flex-col gap-1", !first && "border-t border-dashed border-line pt-1.5")}>
      {keys.length ? keys.map(([k, v]) => {
        const old = was?.some((w) => k in w && same(w[k], v)), added = was && !was.some((w) => k in w)
        return (
          <div key={k} className="min-w-0">
            <dt className="font-mono text-xs text-fg-3">{k}{was && !old ? <span className="text-ok">{added ? " new" : " changed"}</span> : null}</dt>
            <dd className={cn("max-h-32 overflow-auto font-mono text-sm whitespace-pre-wrap [overflow-wrap:anywhere]", was && old ? "text-fg-3" : "text-fg")}>{say(v) || <span className="text-fg-3">empty</span>}</dd>
          </div>
        )
      }) : <p className="text-sm text-fg-3">Nothing in it</p>}
    </dl>
  )
}

const more = (shown: number, all: number) => (all > shown ? <p className="num border-t border-dashed border-line pt-1.5 text-sm text-fg-3">and {int(all - shown)} more</p> : null)

export function PassedRows({ rows, label }: { rows: Unit[]; label: string }) {
  return (
    <ol aria-label={label} className="flex flex-col gap-2">
      {rows.map((u, i) => {
        const before = Array.isArray(u.before) ? u.before : [u.before], many = Array.isArray(u.before)
        return (
          <li key={i} className="grid rounded-md border border-line @2xl:grid-cols-2">
            <div className="flex min-w-0 flex-col gap-1.5 px-3 py-2">
              <p className="num text-sm text-fg-2">{many ? `${int(u.of)} ${u.of === 1 ? "row" : "rows"} together` : `Row ${int(i + 1)}`}</p>
              {before.map((r, n) => <One key={n} row={r} first={!n} />)}{more(before.length, u.of)}
            </div>
            <div className="flex min-w-0 flex-col gap-1.5 border-line bg-raised/40 px-3 py-2 max-@2xl:border-t @2xl:border-l">
              {u.error ? <><p className="text-sm text-err">Failed</p><p className="font-mono text-sm text-err [overflow-wrap:anywhere]">{u.error}</p></>
                : <><p className="num text-sm text-fg-2">{!u.made ? "Left out" : many ? `${int(u.made)} go on` : u.made > 1 ? `Becomes ${int(u.made)}` : "Goes on"}</p>
                  {u.after.map((r, n) => <One key={n} row={r} was={before} first={!n} />)}{more(u.after.length, u.made)}</>}
            </div>
          </li>
        )
      })}
    </ol>
  )
}

export function PlainRows({ rows, label }: { rows: Row[]; label: string }) {
  return <ol aria-label={label} className="flex flex-col gap-2">{rows.map((r, i) => <li key={i} className="rounded-md border border-line px-3 py-2"><p className="num mb-1.5 text-sm text-fg-2">Row {int(i + 1)}</p><One row={r} first /></li>)}</ol>
}
