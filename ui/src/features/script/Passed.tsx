/** Rows before and after a block, side by side. What the block left as it was is dim, so that what it did stands out. */
import { Fragment } from "react"
import { cn } from "cn"

import { int } from "@/lib/format"
import type { Passed as Unit, Row } from "./domain"

const say = (v: unknown): string => (typeof v === "string" ? v : JSON.stringify(v, null, 1) ?? "")
const same = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b)

interface Turn { role: string; content: unknown }
const isChat = (v: unknown): v is Turn[] => Array.isArray(v) && v.length > 0 && v.every((m) => typeof (m as Turn | null)?.role === "string" && "content" in (m as Turn))

/** `was`: the row it was before. */
function One({ row, was, first }: { row: Row; was?: Row; first?: boolean }) {
  const keys = Object.entries(row)
  return (
    <dl className={cn("flex flex-col gap-1", !first && "border-t border-dashed border-line pt-1.5")}>
      {keys.length ? keys.map(([k, v]) => {
        const old = was && k in was && same(was[k], v)
        return (
          <div key={k} className="min-w-0">
            <dt className="font-mono text-xs text-fg-3">{k}{was && !old ? <span className="text-ok">{k in was ? " changed" : " new"}</span> : null}</dt>
            <dd tabIndex={0} className={cn("max-h-32 overflow-auto font-mono text-sm whitespace-pre-wrap [overflow-wrap:anywhere]", old ? "text-fg-3" : "text-fg")}>
              {isChat(v) ? v.map((m, n) => <span key={n} className="block"><span className="text-fg-3">{m.role}: </span>{say(m.content)}</span>) : say(v) || <span className="text-fg-3">empty</span>}
            </dd>
          </div>
        )
      }) : <p className="text-sm text-fg-3">Nothing in it</p>}
    </dl>
  )
}

const Pair = ({ was, title, after, says, error }: { was: Row | null; title: string; after: Row[]; says: string; error?: string | null }) => (
  <li className="grid rounded-md border border-line @2xl:grid-cols-2">
    <div className="flex min-w-0 flex-col gap-1.5 px-3 py-2"><p className="num text-sm text-fg-2">{title}</p>{was ? <One row={was} first /> : null}</div>
    <div className="flex min-w-0 flex-col gap-1.5 border-line bg-raised/40 px-3 py-2 max-@2xl:border-t @2xl:border-l">
      {error ? <><p className="text-sm text-err">Failed</p><p className="font-mono text-sm text-err [overflow-wrap:anywhere]">{error}</p></>
        : <><p className={cn("num text-sm", after.length ? "text-fg-2" : "text-warn")}>{says}</p>{after.map((r, n) => <One key={n} row={r} was={was ?? undefined} first={!n} />)}</>}
    </div>
  </li>
)
const became = (n: number) => (!n ? "Left out" : n > 1 ? `Becomes ${int(n)}` : "Goes on")
/** A batch begins with what became of it as a whole; then its rows, one by one. */
const together = (u: Unit, before: Row[]) => {
  const made = u.after.filter((_, n) => u.from?.[n] == null)
  return [
    <li key="all" className="num text-sm text-fg-2">{u.error ? <span className="text-err">{`${int(u.of)} rows together failed: ${u.error}`}</span> : `${int(u.of)} ${u.of === 1 ? "row" : "rows"} together, ${int(u.made)} go on.${u.of > before.length ? ` The first ${int(before.length)}:` : ""}`}</li>,
    ...(u.error ? [] : before.map((r, n) => { const mine = u.after.filter((_, k) => u.from?.[k] === n); return <Pair key={n} was={r} title={`Row ${int(n + 1)}`} after={mine} says={became(mine.length)} /> })),
    ...(made.length ? [<Pair key="new" was={null} title="From all of them" after={made} says={`${int(made.length)} new`} />] : []),
  ]
}

export function PassedRows({ rows, label }: { rows: Unit[]; label: string }) {
  return (
    <ol aria-label={label} className="flex flex-col gap-2">
      {rows.map((u, i) => (Array.isArray(u.before) ? <Fragment key={i}>{together(u, u.before)}</Fragment> : <Pair key={i} was={u.before} title={`Row ${int(i + 1)}`} after={u.after} says={became(u.made)} error={u.error} />))}
    </ol>
  )
}

export function PlainRows({ rows, label }: { rows: Row[]; label: string }) {
  return <ol aria-label={label} className="flex flex-col gap-2">{rows.map((r, i) => <li key={i} className="rounded-md border border-line px-3 py-2"><p className="num mb-1.5 text-sm text-fg-2">Row {int(i + 1)}</p><One row={r} first /></li>)}</ol>
}
