/** What a block can be begun from: the ready-made ones by what they are for, and the flows the owner kept. */
import { IconTrash } from "@tabler/icons-react"

import { IconButton } from "@/components/ui/button"
import { Skeleton } from "@/components/ui/panel"
import type { Block, Ready } from "./domain"

const card = "flex h-full w-full flex-col rounded-md border border-line px-3 py-2 text-left transition-colors hover:border-line-strong hover:bg-hover disabled:opacity-45"

export function Gallery({ ready, full, add, drop }: { ready: Ready | null; full: number; add(blocks: Omit<Block, "id">[]): void; drop(id: string): void }) {
  if (!ready) return <Skeleton className="h-64" />
  const own = "Your own", groups = [...new Set([own, ...ready.blocks.map((b) => b.group)])]
  return (
    <section aria-label="Add a block" className="flex flex-col gap-4">
      {ready.flows.length ? (
        <div>
          <h3 className="mb-1.5 text-sm font-medium text-fg-2">Whole flows</h3>
          <ul className="grid gap-2 @3xl:grid-cols-2">
            {ready.flows.map((f) => (
              <li key={f.id ?? f.name} className="flex items-center gap-1">
                <button type="button" className={card} disabled={f.blocks.length > full} onClick={() => add(f.blocks)}><span className="font-medium">{f.name}</span><span className="text-sm text-pretty text-fg-3">{f.blocks.map((b, n) => b.name || `Block ${n + 1}`).join(", then ")}</span></button>
                {f.id ? <IconButton label={`Forget the flow ${f.name}`} size="sm" onClick={() => drop(f.id!)}><IconTrash /></IconButton> : null}
              </li>
            ))}
          </ul>
        </div>
      ) : null}
      {groups.map((g) => (
        <div key={g}>
          <h3 className="mb-1.5 text-sm font-medium text-fg-2">{g}</h3>
          {g === own ? <p className="mb-1.5 text-sm text-pretty text-fg-3">Write the Python yourself, or tell the assistant what the rows should become: it writes the block here, and you take it or not.</p> : null}
          <ul className="grid gap-2 @3xl:grid-cols-2">
            {ready.blocks.filter((b) => b.group === g).map((b) => (
              <li key={b.id}><button type="button" className={card} onClick={() => add([{ name: b.group === own ? "" : b.name, text: b.text, workers: 8, ...(b.batch !== undefined ? { batch: b.batch } : {}), ...(b.asks ? { asks: b.asks } : {}) }])}>
                <span className="font-medium">{b.name}</span><span className="text-sm text-pretty text-fg-3">{b.what}</span>
              </button></li>
            ))}
          </ul>
        </div>
      ))}
    </section>
  )
}
