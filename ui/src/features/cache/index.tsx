/** The Cache view of the Engine page: how much of the cards, the RAM and the SSD each cache holds, and a reset for each. */
import { useState } from "react"
import { IconDatabaseOff } from "@tabler/icons-react"
import { Link } from "react-router"
import { cn } from "cn"

import { api, ApiError } from "@/api/client"
import type { CacheRow, CachesResponse } from "@/api/types"
import { useEngine } from "@/app/engine"
import { Button } from "@/components/ui/button"
import { Meter } from "@/components/ui/meter"
import { Confirm } from "@/components/ui/overlay"
import { Empty, ErrorNote, Panel, Skeleton } from "@/components/ui/panel"
import { toast } from "@/components/ui/toast"
import { AsOf } from "@/features/engine/as-of"
import { ExpertMatrix } from "@/features/engine/matrix-panel"
import { bytes, percent } from "@/lib/format"
import { usePoll } from "@/lib/usePoll"
import { ENGINE_NOTE, figures, grouped, lanes, noteOf, sizeOf, textOf, type Lane, type Place } from "./caches"

/** A place has one hue; its caches are steps of it, the largest the strongest. */
const TONES: Record<Place, readonly string[]> = {
  vram: ["bg-gpu0", "bg-gpu0/65", "bg-gpu0/40", "bg-gpu0/25"],
  ram: ["bg-ram", "bg-ram/65", "bg-ram/40", "bg-ram/25"],
  ssd: ["bg-fg-2", "bg-fg-2/65", "bg-fg-2/40", "bg-fg-2/25"],
}
const tone = (place: Place, i: number) => TONES[place][Math.min(i, TONES[place].length - 1)]
const show = (key: string) => {
  const row = document.getElementById(`cache-${key}`)
  row?.scrollIntoView({ block: "center", behavior: "smooth" })
  row?.focus({ preventScroll: true })
}

/** The experts as the learned profile has placed them. */
const Learned = () => <ExpertMatrix main={useEngine().frame?.hardware?.gpus?.[0]?.index} />

export default function CacheView() {
  const feed = usePoll<CachesResponse>("caches", () => api.control.caches(), { intervalMs: 4000 }), [ask, setAsk] = useState<CacheRow | null>(null), [open, setOpen] = useState(false)
  const old = feed.error instanceof ApiError && feed.error.status === 404, d = feed.data

  // what became of each one asked for: "" while the engine has not taken it, which can last as long as the reply it is at; else why it was not emptied
  const [asked, setAsked] = useState<Record<string, string>>({})
  const reset = () => {
    if (!ask) return
    const { key } = ask, t = textOf(key)
    setAsked((a) => ({ ...a, [key]: "" }))
    api.control.cacheReset(key).then((r) => {
      setAsked(({ [key]: _done, ...rest }) => rest)
      toast(t.done ?? `${t.label}: emptied, ${bytes(r.freed)} freed`)
      feed.refresh()
    }, (e) => setAsked((a) => ({ ...a, [key]: e instanceof Error ? e.message : String(e) })))
  }

  return (
    <>
      <p className="mb-3 text-sm text-pretty text-fg-3">Kept to be faster. Each fills again by itself, so a reset costs time, never your data.</p>
      {old ? <Empty icon={<IconDatabaseOff />} title="This server cannot list its caches">It is older than this page. The next release brings it.</Empty>
        : !d ? (feed.error ? <ErrorNote action={<Button size="sm" onClick={feed.refresh}>Try again</Button>}>The caches could not be read: {feed.error instanceof Error ? feed.error.message : String(feed.error)}</ErrorNote>
          : <div className="grid gap-4"><Skeleton className="h-48" /><Skeleton className="h-80" /></div>)
        : (
          <div className="grid grid-cols-1 gap-4">
            {feed.stale ? <ErrorNote action={<Button size="sm" onClick={feed.refresh}>Try again</Button>}>The server does not answer. These are the last figures.</ErrorNote> : null}
            {ENGINE_NOTE[d.engine] ? <p role="status" className="text-sm text-fg-2">{ENGINE_NOTE[d.engine]}</p> : null}
            <AsOf s={d.as_of_s} />
            <Panel title="Where they are"><div className="grid gap-6 pt-1 lg:grid-cols-3">{lanes(d).map((l) => <Bar key={l.place} lane={l} />)}</div></Panel>
            {grouped(d.caches).map((g) => (
              <div key={g.title} className="flex min-w-0 flex-col gap-4">
                <Panel title={g.title} note={g.note}><ul className="divide-y divide-line">{g.rows.map((r) => <Row key={r.key} r={r} asked={asked[r.key]} onReset={(row) => { setAsk(row); setOpen(true) }} />)}</ul></Panel>
                {g.rows.some((r) => r.key === "expert-profile") ? <Learned /> : null}
              </div>
            ))}
          </div>
        )}
      <Confirm open={open} onOpenChange={setOpen} title={ask ? `Reset "${textOf(ask.key).label}"?` : ""} description={ask ? textOf(ask.key).lost : ""} action="Reset cache" onConfirm={reset} />
    </>
  )
}

function Bar({ lane: l }: { lane: Lane }) {
  return (
    <section aria-label={l.label} className="min-w-0">
      <div className="flex flex-wrap items-baseline justify-between gap-x-3">
        <h3 className="text-sm text-fg-2">{l.label}</h3>
        <p className="num text-sm text-fg-3">{percent(l.caches, l.total)} of {bytes(l.total)}</p>
      </div>
      <p className="num text-3xl font-semibold tracking-tight">{bytes(l.caches)}</p>
      <Meter className="my-2 h-3" total={l.total} label={`${l.label}: caches hold ${bytes(l.caches)} of ${bytes(l.total)}, everything else ${bytes(l.other)}`}
        parts={[...l.rows.map((r, i) => ({ label: textOf(r.key).label, value: r.bytes, className: tone(l.place, i) })), { label: "Everything else", value: l.other, className: "bg-line-strong" }]} />
      <ul className="text-sm">
        {l.rows.map((r, i) => (
          <li key={r.key}>
            <button type="button" onClick={() => show(r.key)} className="flex min-h-7 w-full items-center gap-2 rounded-sm text-left text-fg-2 hover:text-fg">
              <i aria-hidden="true" className={cn("size-2 shrink-0 rounded-xs", tone(l.place, i))} /><span className="min-w-0 flex-1">{textOf(r.key).label}</span><span className="num text-fg">{bytes(r.bytes)}</span>
            </button>
          </li>
        ))}
        <li className="flex min-h-7 items-center gap-2 text-fg-3"><i aria-hidden="true" className="size-2 shrink-0 rounded-xs bg-line-strong" /><span className="flex-1">Everything else</span><span className="num">{bytes(l.other)}</span></li>
      </ul>
    </section>
  )
}

const WHERE: Record<Place, string> = { vram: "Graphics cards", ram: "RAM", ssd: "SSD" }
function Row({ r, asked, onReset }: { r: CacheRow; asked?: string; onReset(r: CacheRow): void }) {
  const t = textOf(r.key), note = noteOf(r), facts = figures(r), full = r.room > 0 && r.room !== r.bytes
  return (
    <li id={`cache-${r.key}`} tabIndex={-1} className="grid gap-x-6 gap-y-2 py-3 first:pt-1 last:pb-0 md:grid-cols-[minmax(0,1fr)_15rem_7.5rem] md:items-center">
      <div className="min-w-0">
        <h3 className="font-medium">{t.label}</h3>
        <p className="text-sm text-pretty text-fg-2">{t.what}</p>
        {facts.length || note ? <p className="num mt-0.5 text-sm text-pretty text-fg-3">{[note, ...facts].filter(Boolean).join(" · ")}</p> : null}
        {asked ? <p role="alert" className="mt-0.5 text-sm text-pretty text-err">Not emptied: {asked}</p> : asked === "" ? <p role="status" className="mt-0.5 text-sm text-pretty text-fg-2">Being emptied. The engine does it as soon as it can, at the latest after the replies it is writing.</p> : null}
      </div>
      <div className="min-w-0">
        <p className="flex flex-wrap items-baseline justify-between gap-x-3 text-sm"><span className="num text-fg">{sizeOf(r)}</span><span className="text-fg-3">{WHERE[r.place]}</span></p>
        {full ? <Meter className="mt-1.5" total={r.room} label={`${t.label}: ${sizeOf(r)}`} parts={[{ label: "Held", value: r.bytes, className: tone(r.place, 0) }]} /> : null}
      </div>
      <div className="md:text-right">
        {r.reset ? <Button disabled={asked === ""} onClick={() => onReset(r)} aria-label={`Reset cache: ${t.label}`}>Reset cache</Button>
          : r.key === "experts-kept" ? <Link to="/engine/settings?q=fast-start" className="rounded-sm text-sm text-fg-2 underline underline-offset-3 hover:text-fg">Fast restart</Link>
          : <span className="text-sm text-fg-3">No reset now</span>}
      </div>
    </li>
  )
}
