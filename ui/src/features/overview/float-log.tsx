/** The newest lines of the log over the picture, the newest on top, fading downwards. The Log page has them all. */
import { cn } from "cn"

import { api } from "@/api/client"
import { Rows } from "@/components/motion"
import { LEVEL } from "@/features/engine/log-data"
import { clock, int } from "@/lib/format"
import { usePoll } from "@/lib/usePoll"
import { newestFeed, said } from "./float-data"

const feed = newestFeed(api)

export function FloatLog({ className }: { className?: string }) {
  const lines = usePoll("overview-log", feed, { intervalMs: 1500 }).data ?? []
  if (!lines.length) return null
  return (
    <Rows as="ul" aria-label="Newest log lines" className={cn("pointer-events-none grid content-start gap-1.5 overflow-hidden [text-shadow:0_0_4px_var(--bg),0_0_2px_var(--bg)] text-left font-mono text-xs [mask-image:linear-gradient(#000_30%,transparent)]", className)}>
      {said(lines).map((e) => {
        const l = e.lines.at(-1)!
        return (
          <li key={e.key} className="flex min-w-0 gap-2">
            <span className="num shrink-0 text-fg-3">{clock(l.t)}</span>
            <span className={cn("min-w-0 flex-1 truncate", l.level === "err" ? "text-err" : l.level === "warn" ? "text-warn" : "text-fg-2")}>{LEVEL[l.level] ? <span className="sr-only">{LEVEL[l.level]}: </span> : null}{l.text}{e.lines.length > 1 ? <span className="num text-fg-3"> ({int(e.lines.length)} like it)</span> : null}</span>
          </li>
        )
      })}
    </Rows>
  )
}
