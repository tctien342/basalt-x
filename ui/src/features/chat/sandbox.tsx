// The sandbox of the chat in the column beside it: what its tools use now, or used last, its disk, and its files.
import { lazy, Suspense, useEffect, useRef, useState } from "react"
import { IconChevronRight, IconFile, IconFolder } from "@tabler/icons-react"
import { cn } from "cn"

import { Status } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Panel } from "@/components/ui/panel"
import { ago, duration, fixed, int } from "@/lib/format"
import { useNow } from "@/lib/useNow"
import { sizeWords } from "./attach"
import { canEdit } from "./edit"
import type { Folder, Newest } from "./folder"
import { useChat, useThreads } from "./threads"
import { drawn, type Line } from "./usage"

const FolderFiles = lazy(() => import("./folder-files"))
const W = 120, H = 28

const left = (s: number) => (s <= 0 ? "soon" : s < 3600 ? `in ${Math.max(1, Math.round(s / 60))} min` : s < 172_800 ? `in ${Math.round(s / 3600)} h` : `in ${Math.round(s / 86_400)} days`)

/** One figure over its last minute. `note` stands beside the name, and is read behind the figure. */
function Gauge({ name, figure, unit, note, line, of, on }: { name: string; figure: string; unit?: string; note?: string; line?: Line; of: "cores" | "memory"; on: boolean }) {
  const path = line ? drawn(line.points, of, of === "cores" ? line.cpus : line.room, W, H) : null
  return (
    <div className="min-w-0">
      <dt className="flex justify-between gap-2 text-sm text-fg-2">{name}{note ? <span aria-hidden="true" className="num truncate text-fg-3">{note}</span> : null}</dt>
      <dd className={cn("num text-lg leading-6 font-semibold whitespace-nowrap", !on && "text-fg-2")}>{figure}{unit ? <span className="ml-1 text-sm font-normal text-fg-3">{unit}</span> : null}{note ? <span className="sr-only">, {note}</span> : null}</dd>
      {path ? (
        <svg aria-hidden="true" viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" className={cn("mt-1 block h-7 w-full overflow-hidden border-b border-line-strong", on ? "text-fg" : "text-fg-3")}>
          <path d={path.area} fill="currentColor" fillOpacity={0.14} /><path d={path.line} fill="none" stroke="currentColor" strokeWidth={1.5} strokeLinejoin="round" vectorEffect="non-scaling-stroke" />
        </svg>
      ) : null}
    </div>
  )
}

export function Sandbox({ folder: f, line, refresh, onSeen }: { folder: Folder | undefined; line: Line | undefined; refresh(): void; onSeen(seen: boolean): void }) {
  const can = useChat(canEdit), chat = useThreads((t) => t.current), clock = useNow(10), [open, setOpen] = useState<{ file?: Newest } | null>(null), box = useRef<HTMLDivElement>(null), shown = !!f && (f.exists || can || !!f.cleared)
  useEffect(() => {
    if (!shown || typeof IntersectionObserver === "undefined") return
    const eye = new IntersectionObserver((all) => onSeen(all.at(-1)!.isIntersecting))
    eye.observe(box.current!)
    return () => { eye.disconnect(); onSeen(false) }
  }, [shown, onSeen])
  if (!f || !shown) return null
  const runs = f.jobs.filter((j) => j.state === "running").length, now = f.usage?.now, last = f.usage?.last, cores = line?.points.at(-1)?.cores ?? 0, disk = f.disk, newest = f.newest?.slice(0, now || last ? 1 : 2)       // the column is short
  const quiet = [now ? `${int(now.processes)} ${now.processes === 1 ? "process" : "processes"}` : "", typeof f.network === "boolean" ? `Network ${f.network ? "on" : "off"}` : "", f.exists && !f.running ? `Cleared ${left((f.until ?? clock) - clock)}` : !f.exists && f.cleared ? `Cleared ${ago(f.cleared.at, clock)}` : ""].filter(Boolean)
  return (
    <Panel title="Sandbox" className="shrink-0 animate-none!" actions={<Status tone={f.running ? "ember" : f.exists ? "ok" : f.cleared ? "warn" : "neutral"} live={f.running} className="text-sm">{f.running ? (runs > 1 ? `${runs} running` : "Running") : f.exists ? "Idle" : f.cleared ? "Cleared" : "Not started"}</Status>}>
      <div ref={box} className="grid gap-2.5">
        {now ? (
          <dl className="grid grid-cols-2 gap-x-4">
            <Gauge on name="CPU" figure={fixed(cores)} unit="cores" note={now.cpus === null ? undefined : `of ${+now.cpus.toFixed(1)}`} line={line} of="cores" />
            <Gauge on name="Memory" figure={sizeWords(now.memory)} note={now.room === null ? undefined : `of ${sizeWords(now.room)}`} line={line} of="memory" />
          </dl>
        ) : last ? (
          <dl title={`The last run of a second or more took ${duration(last.seconds)}`} className="grid grid-cols-2 gap-x-4">
            <Gauge on={false} name="CPU" figure={duration(last.cpu)} note="last run" line={line} of="cores" />
            <Gauge on={false} name="Memory" figure={sizeWords(last.peak)} note="peak" line={line} of="memory" />
          </dl>
        ) : f.exists ? (
          // at rest nothing runs in it, so nothing is used; while a run has not been read yet its use is not known
          <dl title={f.running ? undefined : "Nothing runs in it now. Runs under a second leave no figures."} className="grid grid-cols-2 gap-x-4">
            <Gauge on={false} name="CPU" figure={f.running ? "–" : "0"} unit="cores" of="cores" />
            <Gauge on={false} name="Memory" figure={f.running ? "–" : "0"} unit="MB" of="memory" />
          </dl>
        ) : null}
        <div>
          <div className="flex items-center justify-between gap-2">
            <Button size="sm" variant="ghost" className="-ml-2.5" onClick={() => setOpen({})}><IconFolder />{f.files ? `${f.more ? "Over " : ""}${int(f.files)} ${f.files === 1 ? "file" : "files"}` : "Files"}<IconChevronRight className="-ml-0.5 text-fg-3" /></Button>
            {disk ? <span className="num truncate text-sm text-fg-3">{sizeWords(disk.used)} of {sizeWords(disk.most)}</span> : null}
          </div>
          {disk ? <div aria-hidden="true" className="mt-0.5 h-1 overflow-hidden rounded-full bg-raised"><div className={cn("h-full rounded-full bg-fg-2", disk.used > 0 && "min-w-1")} style={{ width: `${Math.min(100, (disk.used / disk.most) * 100)}%` }} /></div> : null}
          {newest?.length ? (
            <ul aria-label="Newest files" className="-mx-1.5 mt-1.5">
              {newest.map((n) => <li key={n.path}><button type="button" title={n.path} onClick={() => setOpen({ file: n })} className="flex min-h-7 w-full items-center gap-1.5 rounded-sm px-1.5 text-left text-sm transition-colors hover:bg-hover"><IconFile aria-hidden="true" className="size-4 shrink-0 text-fg-3" /><span className="min-w-0 flex-1 truncate">{n.path.slice(n.path.lastIndexOf("/") + 1)}</span><span className="num shrink-0 text-fg-3">{sizeWords(n.size)}</span></button></li>)}
            </ul>
          ) : null}
        </div>
        {quiet.length ? <p className="num text-xs text-fg-3">{quiet.join(" · ")}</p> : null}
      </div>
      <Suspense fallback={null}>{open ? <FolderFiles key={chat} chat={chat} folder={f} start={open.file} onChanged={refresh} onClose={() => setOpen(null)} /> : null}</Suspense>
    </Panel>
  )
}
