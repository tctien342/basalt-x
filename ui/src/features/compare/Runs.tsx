// The last runs, kept in this browser.
import { IconPencil, IconTrash } from "@tabler/icons-react"
import { cn } from "cn"

import { Avatar } from "@/components/avatar"
import { Rows } from "@/components/motion"
import { Status } from "@/components/ui/badge"
import { IconButton } from "@/components/ui/button"
import { Sheet } from "@/components/ui/overlay"
import { Empty } from "@/components/ui/panel"
import { toast } from "@/components/ui/toast"
import { modelLooks } from "@/features/chat/store"
import { lookOf } from "@/lib/avatar"
import { ago } from "@/lib/format"
import { useNow } from "@/lib/useNow"
import { KIND_ICON } from "./choices"
import { timesOf } from "./domain"
import { KEEP } from "./kept"
import { compare, useCompare } from "./store"

export function Runs({ open, onOpenChange }: { open: boolean; onOpenChange(o: boolean): void }) {
  const runs = useCompare((s) => s.runs), shown = useCompare((s) => s.shown), busy = useCompare((s) => s.busy), models = useCompare((s) => s.models), unkept = useCompare((s) => s.unkept), now = useNow(), looks = modelLooks(models ?? [])
  const remove = (id: string) => { const back = compare.remove(id); if (back) toast("Run deleted", { action: { label: "Undo", run: back } }) }
  return (
    <Sheet open={open} onOpenChange={onOpenChange} title="Last runs" description={unkept ? "This browser does not keep them: they are gone when the page is closed." : `The last ${KEEP}, kept in this browser only.`}>
      {runs.length ? (
        <Rows as="ul" className="flex flex-col gap-0.5">
          {runs.map((r) => {
            const Icon = KIND_ICON[r.kind]
            return (
              <li key={r.id} className={cn("group relative -mx-2 flex items-start gap-2.5 rounded-md px-2 py-2.5 transition-colors", r.id === shown ? "bg-raised" : "hover:bg-hover")}>
                <Icon aria-hidden="true" className="mt-0.5 size-4 shrink-0 text-fg-3" />
                <div className="min-w-0 flex-1">
                  <button type="button" aria-current={r.id === shown || undefined} onClick={() => { compare.show(r.id); onOpenChange(false) }} className="line-clamp-2 text-left font-medium [overflow-wrap:anywhere] after:absolute after:inset-0 after:content-['']">{r.prompt}</button>
                  <div className="mt-1.5 flex items-center gap-2 text-sm text-fg-3">
                    {r.hidden ? <span>{r.order.length} aliases, names hidden</span> : <span className="flex -space-x-1.5">{r.sides.slice(0, r.order.length).map((s, i) => <Avatar key={i} look={lookOf(looks, s.model)} size={20} />)}</span>}
                    {timesOf(r) > 1 ? <span className="num">{timesOf(r)}x</span> : null}
                    {r.id === busy ? <Status tone="ember" live>At work</Status> : <span>{ago(r.at, now)}</span>}
                  </div>
                </div>
                <span className="relative flex shrink-0">
                  <IconButton label="Use this prompt again" size="sm" onClick={() => { compare.reuse(r.id); onOpenChange(false) }}><IconPencil /></IconButton>
                  <IconButton label="Delete run" size="sm" disabled={r.id === busy} onClick={() => remove(r.id)}><IconTrash /></IconButton>
                </span>
              </li>
            )
          })}
        </Rows>
      ) : <Empty title="No runs yet">What you compare is kept here, with all outputs.</Empty>}
    </Sheet>
  )
}
