import { useState } from "react"
import { Link } from "react-router"
import { cn } from "cn"

import type { InboxItem } from "@/api/types"
import { Badge, Status } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Confirm } from "@/components/ui/overlay"
import { ago } from "@/lib/format"
import { useNow } from "@/lib/useNow"
import { Chips } from "./List"
import { canRestore, catLabel, curated, dateTime, inboxStatus, rawVersion, type Version } from "./model"

interface Props { item: InboxItem; href(id: string): string; onRestore(): void; onDismiss(): Promise<void> }

const link = "rounded-sm text-fg underline underline-offset-3 hover:opacity-75"

function Column({ heading, version, changed, sameText }: { heading: string; version: Version; changed?: Set<keyof Version>; sameText?: boolean }) {
  const mark = (k: keyof Version) => (changed?.has(k) ? <Badge className="ml-2 align-middle">Changed</Badge> : null)
  return (
    <section className="min-w-0 py-3">
      <h3 className="text-sm text-fg-3">{heading}</h3>
      <p className="mt-2 font-semibold break-words">{version.title || "(no title)"}{mark("title")}</p>
      <p className="mt-1 flex flex-wrap items-center gap-x-2.5 gap-y-1">
        <span className="text-sm text-fg-2">{catLabel(version.category)}{mark("category")}</span>
        <Chips kind={version.kind} tags={version.tags} />{mark("kind")}{mark("tags")}
      </p>
      {sameText ? <p className="mt-2 text-fg-3">Same text as the agent wrote.</p> : <p className="mt-2 leading-7 break-words whitespace-pre-wrap">{version.text}</p>}
      {changed?.has("text") ? <Badge className="mt-2">Changed</Badge> : null}
    </section>
  )
}

export function InboxNote({ item, href, onRestore, onDismiss }: Props) {
  const [dismissing, setDismissing] = useState(false)
  const s = inboxStatus(item.status), made = curated(item), now = useNow(10)
  const final = item.note ? <Link className={link} to={href(item.note)}>{item.note}</Link> : null
  const outcome = item.status === "processing" ? "The curator has not decided yet."
    : item.status === "rejected" ? "The curator rejected it, so agents do not see it."
    : item.status === "merged" ? "The curator merged it into" : item.status === "accepted" ? "The curator saved it as" : ""
  const facts = [item.id, `written ${ago(item.created, now)}`, item.alias ? `by ${item.alias}` : "", item.conv ? `conversation ${item.conv}` : "", item.replaces ? `meant to replace ${item.replaces}` : "", item.tries ? `${item.tries} ${item.tries === 1 ? "try" : "tries"}` : ""].filter(Boolean)
  return (
    <article className="@container">
      <div className="flex flex-wrap items-start gap-x-4 gap-y-2">
        <h2 className="min-w-0 flex-1 basis-60 text-xl font-semibold tracking-tight text-balance break-words">{item.title || "(untitled)"}</h2>
        <div className="flex gap-2">
          {canRestore(item) ? <Button size="sm" onClick={onRestore}>Restore</Button> : null}
          <Button size="sm" variant="ghost" onClick={() => setDismissing(true)}>Dismiss</Button>
        </div>
      </div>
      <p className="mt-2 flex flex-wrap items-baseline gap-x-3"><Status tone={s.tone} className="font-medium">{s.word}</Status><span className="text-fg-2">{outcome}{final ? <> {final}.</> : null}</span></p>
      {item.reason ? <p className={cn("mt-1 max-w-[70ch]", item.status === "rejected" ? "text-fg" : "text-fg-2")}><span className="text-fg-3">Reason: </span>{item.reason}</p> : null}
      <div className={cn("mt-4 grid border-t border-line", made && "divide-y divide-line @lg:grid-cols-2 @lg:divide-x @lg:divide-y-0 @lg:[&>section+section]:pl-4 @lg:[&>section]:pr-4")}>
        <Column heading="The agent wrote" version={rawVersion(item)} />
        {made ? <Column heading={made.changed.size ? "The curator made of it" : "The curator kept it unchanged"} version={made.version} changed={made.changed} sameText={!made.changed.has("text")} /> : null}
      </div>
      {canRestore(item) ? <p className="mt-2 max-w-[70ch] text-sm text-fg-3">Restore saves the text exactly as the agent wrote it, and can be undone. Dismiss takes it out of the inbox; it stays in the database.</p> : null}
      <p className="mt-3 flex flex-wrap gap-x-4 border-t border-line pt-3 text-sm break-all text-fg-3" title={`Written ${dateTime(item.created)}`}>{facts.map((f) => <span key={f}>{f}</span>)}</p>
      <Confirm open={dismissing} onOpenChange={setDismissing} title="Dismiss this note" action="Dismiss" onConfirm={onDismiss}
        description="It leaves the inbox and cannot be brought back from this page. It stays in the database." />
    </article>
  )
}
