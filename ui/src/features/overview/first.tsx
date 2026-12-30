import { Link } from "react-router"
import { IconCopy } from "@tabler/icons-react"

import type { Frame } from "@/app/engine"
import { IconButton } from "@/components/ui/button"
import { Panel } from "@/components/ui/panel"
import { copyText } from "@/features/engine/copy"
import { clientRequests } from "@/lib/requests"
import { getSessionKey } from "@/lib/storage"

/** The line to try the engine with from a terminal. A key is named, never printed. */
export const curlFor = (origin: string, model: string, key: boolean): string =>
  `curl ${origin}/v1/chat/completions -H "Content-Type: application/json"${key ? ' -H "Authorization: Bearer $KEY"' : ""} -d '${JSON.stringify({ model, messages: [{ role: "user", content: "Hello" }] })}'`

/** Nothing was ever asked. The server's list of requests begins anew with every start; its totals are kept in a file, so they say whether there was one before.
 * They count the server's own warm starts too, so all of them must be in the list. */
export const neverAsked = (f: Frame): boolean => !clientRequests(f.requests).length && f.totals?.requests === f.requests.length

/** In the place of the list of requests while there never was one: where to send the first one. */
export function FirstRequest({ model, className }: { model: string; className?: string }) {
  const origin = location.origin, line = curlFor(origin, model, !!getSessionKey())
  return (
    <Panel title="Send the first request" className={className} bodyClassName="grid content-start gap-3 overflow-y-auto"
      actions={<Link to="/chat?new=1" className="rounded-sm text-sm text-fg-2 underline-offset-3 hover:text-fg hover:underline">Ask in the chat</Link>}>
      <Line label="Address for a client" text={`${origin}/v1`} done="Address copied" />
      <Line label="Or from a terminal" text={line} done="Command copied" />
      <p className="text-sm text-pretty text-fg-3">With an alias whose context size is Infinity, the client's own compaction has to be off. How: Models, the alias, Context.</p>
    </Panel>
  )
}

/** A line to copy, with what it is for over it. */
export function Line({ label, text, done }: { label: string; text: string; done: string }) {
  return (
    <div className="min-w-0">
      <p className="text-sm text-fg-3">{label}</p>
      <div className="flex items-start gap-1"><code className="min-w-0 flex-1 py-1 text-sm [overflow-wrap:anywhere]">{text}</code>
        <IconButton label={`Copy: ${label.toLowerCase()}`} size="sm" onClick={() => void copyText(text, done)}><IconCopy /></IconButton></div>
    </div>
  )
}
