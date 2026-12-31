// The list of grounds for the shared picture: ours, those that a model wrote for the reader, and the way to a new one.
import { lazy, Suspense, useEffect, useState, useSyncExternalStore } from "react"
import { IconPencil, IconPlus } from "@tabler/icons-react"
import { cn } from "cn"
import { RadioGroup } from "radix-ui"

import { IconButton } from "@/components/ui/button"
import { tried } from "@/components/ui/failure"
import { GROUNDS } from "./grounds"
import { moves, own, saidOf, type Row } from "./own"
import { tiles } from "./tiles"
import { WrittenBy } from "./WrittenBy"

const Dialog = lazy(() => import("./GroundDialog"))
/** How an own one is named among all: with its version, as another version is another picture. */
export const ownId = (r: Pick<Row, "id" | "version">): string => `own.${r.id}.${r.version}`

const TILE = "group/tile relative block w-full overflow-hidden rounded-md border border-line bg-raised text-left outline-offset-2 transition-colors hover:border-line-strong focus-visible:outline-2 focus-visible:outline-ember data-[state=checked]:border-ember"
/** `value`: the chosen one, by its id; of an own one without its version it stays chosen when it changes. */
export function GroundList({ value, onChange }: { value: string; onChange(id: string): void }) {
  const { rows, setting, absent, fault } = useSyncExternalStore(own.subscribe, own.get), [edits, setEdits] = useState<string | null>(null)
  useEffect(() => own.watch(), [])
  return (
    <div className="flex shrink-0 flex-col gap-2 lg:min-h-0 lg:w-68">
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5">
        <h3 className="font-medium">Background</h3>
        {setting && !absent ? <WrittenBy label="Custom ones by" value={setting.alias} writer={setting.writer} gone={setting.gone ? setting.alias : null} onChange={(alias) => tried(own.setAll({ alias }))} className="ml-auto lg:ml-0 lg:w-full" /> : null}
      </div>
      <RadioGroup.Root value={value} onValueChange={onChange} aria-label="Background" loop={false}
        className="flex shrink-0 gap-2 overflow-x-auto p-0.5 pb-2 lg:grid lg:min-h-0 lg:flex-1 lg:shrink lg:grid-cols-2 lg:content-start lg:overflow-x-hidden lg:overflow-y-auto lg:pr-2 [&>*]:max-lg:w-34 [&>*]:max-lg:shrink-0">
        {absent ? null : (
          <button type="button" onClick={() => setEdits("")} className="flex aspect-[16/10] flex-col items-center justify-center gap-1 self-start rounded-md border border-dashed border-line-strong text-sm font-medium text-fg-2 transition-colors hover:border-ember hover:text-fg [&_svg]:size-5"><IconPlus aria-hidden="true" />Custom</button>
        )}
        {rows?.map((r) => <Own key={r.id} row={r} onEdit={() => setEdits(r.id)} />)}
        {GROUNDS.map((g) => <Tile key={g.id} id={g.id} value={g.id} name={g.name} />)}
      </RadioGroup.Root>
      {fault && !rows ? <p className="sr-only" role="status">Your own backgrounds did not come. {fault}</p> : null}
      {edits === null ? null : <Suspense fallback={null}><Dialog key={edits ? "one" : "new"} id={edits} onId={setEdits} onUse={(id) => { onChange(id); setEdits(null) }} onClose={() => setEdits(null)} /></Suspense>}
    </div>
  )
}

function Tile({ id, value, name, code, children, disabled }: { id: string; value: string; name: string; code?(): Promise<string | null>; children?: React.ReactNode; disabled?: boolean }) {
  const url = useSyncExternalStore(tiles.subscribe, () => tiles.at(id)), [first] = useState(() => code)
  useEffect(() => { if (id && !disabled) tiles.want(id, first) }, [id, disabled, first])
  return (
    <div className="relative">
      <RadioGroup.Item value={value} disabled={disabled} className={TILE}>
        <span className="block aspect-[16/10] w-full">{url ? <img src={url} alt="" draggable={false} className="fresh size-full object-cover" /> : null}</span>
        <span className="block truncate px-2 py-1 text-sm group-data-[state=checked]/tile:font-semibold">{name}</span>
      </RadioGroup.Item>
      {children}
    </div>
  )
}

function Own({ row, onEdit }: { row: Row; onEdit(): void }) {
  const said = saidOf(row), busy = moves(row), id = row.version ? ownId(row) : ""
  return (
    <Tile key={id} id={id} value={`own.${row.id}`} name={row.name || row.prompt} disabled={!row.version} code={async () => (await own.whole(row.id)).code}>
      {said ? (
        <span role="status" className={cn("pointer-events-none absolute inset-x-1.5 top-1.5 flex w-fit max-w-[70%] items-center gap-1.5 rounded-sm bg-surface/90 px-1.5 text-xs text-fg-2", row.state === "failed" && "text-err")}>
          {busy ? <span aria-hidden="true" className="size-1.5 shrink-0 animate-pulse rounded-full bg-ember motion-reduce:animate-none" /> : null}<span className="truncate">{said}</span>
        </span>
      ) : null}
      <span className="absolute top-1.5 right-1.5 rounded-md bg-surface/90"><IconButton label={`Edit ${row.name || row.prompt}`} size="sm" onClick={onEdit}><IconPencil /></IconButton></span>
    </Tile>
  )
}
