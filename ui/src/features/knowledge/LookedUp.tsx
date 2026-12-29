/** What the model looked up while it wrote: its questions and the passages, for a request and for the chat. */
import { useMemo } from "react"
import { IconSearch } from "@tabler/icons-react"
import { cn } from "cn"

import { waitingOf } from "@/lib/waiting"
import { lookedUp, lookedUpText, plain, type LookedUp } from "./lookUp"

/** The calls in a thinking and the text without them, and what it waits for now. */
export const useLookedUp = (text: string) => useMemo(() => { const { rest, now } = waitingOf(text); return { ...lookedUp(rest), now } }, [text])

export interface PassageLine { heading: string; link: string; source: string; date: string; text: string }
/** Passages as a list; the texts are a stranger's: plain text. */
export function PassageLines({ passages, className }: { passages: PassageLine[]; className?: string }) {
  if (!passages.length) return null
  return (
    <ol aria-label="Passages found" className={cn("grid gap-2 text-sm", className)}>
      {passages.map((p, i) => (
        <li key={i} className="min-w-0 [overflow-wrap:anywhere]">
          {/^https?:\/\//i.test(p.link) ? <a href={p.link} title={p.link} target="_blank" rel="noopener noreferrer" className="rounded-sm text-fg-2 underline underline-offset-3 hover:text-fg">{p.heading || p.link}</a> : <span className="text-fg-2">{p.heading}</span>}
          <span className="num text-fg-3">{[p.source, p.date].filter(Boolean).map((x, n) => <span key={n}> · <span className={x === p.date ? "whitespace-nowrap" : undefined}>{x}</span></span>)}</span>
          {p.text ? <span className="line-clamp-2 text-pretty text-fg-3">{plain(p.text)}</span> : null}
        </li>
      ))}
    </ol>
  )
}

export function LookedUpList({ calls, className }: { calls: LookedUp[]; className?: string }) {
  if (!calls.length) return null
  return (
    <ul aria-label="Looked up while it thought" className={cn("grid gap-3", className)}>
      {calls.map((c, i) => (
        <li key={i} className="flex min-w-0 items-start gap-2">
          <IconSearch aria-hidden="true" className="mt-0.5 size-4 shrink-0 text-fg-3" />
          <div className="min-w-0">
            <p className={cn("text-sm [overflow-wrap:anywhere]", c.error && "text-err")}>{lookedUpText(c)}{c.ms ? <span className="num text-fg-3">, {c.ms}</span> : null}</p>
            <PassageLines passages={c.passages} className="mt-1.5" />
          </div>
        </li>
      ))}
    </ul>
  )
}
