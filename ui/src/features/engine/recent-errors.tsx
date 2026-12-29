/** The last hour's errors, for the Overview. Nothing at all when there are none. */
import { Link } from "react-router"

import { api } from "@/api/client"
import { useEngine } from "@/app/engine"
import { Badge } from "@/components/ui/badge"
import { Panel } from "@/components/ui/panel"
import { ago, int } from "@/lib/format"
import { useNow } from "@/lib/useNow"
import { usePoll } from "@/lib/usePoll"
import { errorFeed, recentErrors } from "./log-data"

const feed = errorFeed(api)

export function RecentErrors({ className }: { className?: string }) {
  const { frame } = useEngine(), log = usePoll("engine-errors", feed, { intervalMs: 15_000 })
  const now = useNow(1), errors = recentErrors(log.data ?? [], frame?.requests ?? [], now)
  if (!errors.length) return null
  return (
    <Panel title="Errors" note={`${int(errors.length)} in the last hour`} className={className}
      actions={<Link to="/engine/log?show=err" className="rounded-sm text-sm text-fg-2 underline-offset-3 hover:text-fg hover:underline">Open the log</Link>}>
      <ul className="divide-y divide-line">
        {errors.slice(0, 5).map((e) => (
          <li key={e.key} className="py-2 first:pt-0 last:pb-0">
            <p className="flex items-center justify-between gap-2"><Badge tone="err">{e.src === "request" ? "Failed request" : `${e.src} error`}</Badge><span className="num text-sm text-fg-3">{ago(e.t, now)}</span></p>
            <p className="mt-1 line-clamp-3 text-sm break-words text-fg-2">{e.text}</p>
          </li>
        ))}
      </ul>
    </Panel>
  )
}
