// "Add from another comparison": a search through the history for answers of the same kind, and then which of them go into the picture.
import { useEffect, useMemo, useRef, useState } from "react"
import { IconArrowLeft } from "@tabler/icons-react"
import { cn } from "cn"

import { Avatar } from "@/components/avatar"
import { Button } from "@/components/ui/button"
import { words } from "@/components/ui/failure"
import { SearchInput } from "@/components/ui/fields"
import { Modal } from "@/components/ui/overlay"
import { Empty, ErrorNote, Skeleton } from "@/components/ui/panel"
import type { Width } from "@/features/chat/live-page"
import { modelLooks } from "@/features/chat/store"
import { lookOf, looksWith } from "@/lib/avatar"
import { useNow } from "@/lib/useNow"
import { levelBeside, whosOf } from "../Column"
import { codeOf, isOpen, MOST, sideAt, withFile, type Kind, type Run, type Side } from "../domain"
import { dayOf } from "../Lists"
import { picture } from "../pictures"
import { compare, useCompare } from "../store"
import { Thumbs } from "../Thumbs"
import type { Row } from "../wire"

/** So many parts of the history are read by themselves until one has something of this kind. */
const PARTS = 5

export function Add({ kind, width, not, room, onAdd, onClose }: { kind: Kind; width: Width; /** They are in the dialog already. */ not: string[]; /** So many aliases may still come in. */ room: number; /** The answers by their place in `sides`. */ onAdd(run: Run, ats: number[]): void; onClose(): void }) {
  const [run, setRun] = useState<Run | null>(null), [picks, setPicks] = useState<ReadonlySet<number>>(new Set()), [fault, setFault] = useState(""), [find, setFind] = useState("")
  const open = (id: string) => { setFault(""); compare.read(id).then((r) => { setPicks(new Set()); setRun(r) }, (e) => setFault(words(e))) }
  return (
    <Modal open onOpenChange={(o) => { if (!o) onClose() }} title="Add from another comparison" description={run ? run.title : `Only ${{ text: "texts", html: "pages", svg: "drawings" }[kind]}, as in this picture.`} size="large" tall
      footer={run ? <><Button variant="ghost" className="mr-auto" onClick={() => setRun(null)}><IconArrowLeft />All of them</Button><Button variant="primary" disabled={!picks.size} onClick={() => onAdd(run, [...picks].sort((a, b) => a - b))}>{picks.size > 1 ? `Add ${picks.size} answers` : "Add answer"}</Button></> : undefined}>
      {fault ? <ErrorNote>It did not come. {fault}</ErrorNote> : null}
      {run ? <Answers run={run} width={width} room={room} picks={picks} onPicks={setPicks} /> : <Past kind={kind} not={not} find={find} onFind={setFind} onOpen={open} />}
    </Modal>
  )
}

function Past({ kind, not, find, onFind, onOpen }: { kind: Kind; not: string[]; find: string; onFind(t: string): void; onOpen(id: string): void }) {
  const [rows, setRows] = useState<Row[] | null>(null), [next, setNext] = useState<string | null>(null), [fault, setFault] = useState(""), now = useNow(), looks = modelLooks(useCompare((s) => s.models) ?? []), turn = useRef(0)
  const fits = (r: Row) => r.kind === kind && !isOpen(r.state) && !not.includes(r.id)
  const read = async (had: Row[], from?: string) => {
    const mine = ++turn.current
    try {
      let all = had, before: string | null | undefined = from
      for (let k = 0; k < PARTS; k++) {
        const r = await compare.past(find, before ?? undefined), more = r.comparisons.filter(fits)
        if (mine !== turn.current) return
        all = [...all, ...more.filter((n) => !all.some((o) => o.id === n.id))]; before = r.next
        if (!before || all.length > had.length) break
      }
      setRows(all); setNext(before ?? null); setFault("")
    } catch (e) { if (mine === turn.current) setFault(words(e)) }
  }
  useEffect(() => { const t = setTimeout(() => void read([]), rows ? 250 : 0); return () => { clearTimeout(t); turn.current++ } }, [find])
  return (
    <div className="flex flex-col gap-3">
      <SearchInput label="Search title and prompt" value={find} onChange={(e) => onFind(e.target.value)} />
      {fault ? <ErrorNote action={<Button size="sm" onClick={() => void read([])}>Ask again</Button>}>The history did not come. {fault}</ErrorNote> : null}
      {!rows ? fault ? null : <div className="grid gap-2">{[1, 2, 3].map((k) => <Skeleton key={k} className="h-14" />)}</div>
        : !rows.length ? <Empty title={find.trim() ? "Nothing found" : "There is no other one"}>{find.trim() ? "No title and no prompt of this kind has these words." : "Answers of the same kind from other comparisons can stand in this picture."}</Empty>
        : (
          <ul className="flex flex-col gap-0.5">
            {rows.map((r) => (
              <li key={r.id} className="relative -mx-2 rounded-md px-2 py-2.5 transition-colors hover:bg-hover">
                <button type="button" onClick={() => onOpen(r.id)} className="line-clamp-2 text-left font-medium [overflow-wrap:anywhere] after:absolute after:inset-0 after:content-['']">{r.title || r.prompt}</button>
                <p className="mt-1.5 flex flex-wrap items-center gap-x-2.5 gap-y-1 text-sm text-fg-3"><span>{dayOf(r.ended ?? r.at, now)}</span>
                  {compare.hides(r.id) ? <span>{r.columns.length} aliases, names hidden</span> : <span className="flex -space-x-1.5" title={r.columns.map((c) => c.display || c.model).join(", ")}>{r.columns.map((c, i) => <Avatar key={i} look={c.avatar || lookOf(looksWith(looks, r.columns.map((x) => x.model)), c.model)} size={20} />)}</span>}{r.repeats > 1 ? <span className="num">{r.repeats}x</span> : null}</p>
                {kind === "text" || compare.hides(r.id) ? null : <Thumbs run={r.id} />}
              </li>
            ))}
          </ul>
        )}
      {next ? <Button className="self-start" onClick={() => void read(rows ?? [], next)}>Older ones</Button> : null}
    </div>
  )
}

function Answers({ run, width, room, picks, onPicks }: { run: Run; width: Width; room: number; picks: ReadonlySet<number>; onPicks(p: ReadonlySet<number>): void }) {
  const models = useCompare((s) => s.models), whos = useMemo(() => whosOf(run, models ?? []), [run, models]), n = run.order.length, full = new Set([...picks].map((at) => at % n)).size >= room
  return (
    <>
      <ul className="grid grid-cols-2 gap-3 md:grid-cols-3">
        {whos.flatMap((w, place) => Array.from({ length: run.times }, (_, round) => {
          const at = sideAt(run, place, round), side = withFile(run.sides[at]), on = picks.has(at), off = !side.text.trim() || (!on && full && ![...picks].some((k) => k % n === at % n)), level = levelBeside(w, whos), name = `${w.hidden ? `Alias ${w.name}` : w.name}${level && `, ${level}`}${run.times > 1 ? `, answer ${round + 1}` : ""}`
          return (
            <li key={at}>
              <button type="button" aria-pressed={on} disabled={off} onClick={() => { const next = new Set(picks); if (on) next.delete(at); else next.add(at); onPicks(next) }} className={cn("flex w-full flex-col overflow-hidden rounded-md border text-left transition-colors disabled:opacity-50", on ? "border-ember" : "border-line enabled:hover:border-line-strong")}>
                <Shot side={side} kind={run.kind} width={width} />
                <span className="flex min-w-0 items-center gap-1.5 px-2.5 py-2 text-sm">{w.hidden ? null : <Avatar look={w.look} size={18} />}<span className="truncate">{name}</span>{side.text.trim() ? null : <span className="ml-auto shrink-0 text-fg-3">No answer</span>}</span>
              </button>
            </li>
          )
        }))}
      </ul>
      {full ? <p role="status" className="mt-3 text-sm text-fg-2">{room ? `A picture has room for ${MOST} aliases.` : `A picture has room for ${MOST} aliases. Leave one out first.`}</p> : null}
    </>
  )
}
/** An answer small: its picture as the cards have it, drawn when it is not there yet, or how its text begins. */
function Shot({ side, kind, width }: { side: Side; kind: Kind; width: Width }) {
  const code = useMemo(() => codeOf(side.text, kind, false), [side.text, kind]), [url, setUrl] = useState("")
  useEffect(() => {
    if (!code) return
    const stop = new AbortController()
    let mine = ""
    picture(code, kind, width, stop.signal).then((p) => { if (p.url !== undefined && !stop.signal.aborted) setUrl(mine = URL.createObjectURL(p.thumb)) }, () => { /* closed before it was there */ })
    return () => { stop.abort(new Error("closed")); if (mine) URL.revokeObjectURL(mine) }
  }, [code, kind, width])
  return <span className="block aspect-[8/5] overflow-hidden border-b border-line bg-raised">{code ? url ? <img src={url} alt="" draggable={false} className="size-full bg-white object-cover" /> : null : <span className="line-clamp-5 px-2.5 py-2 text-xs text-fg-2 [overflow-wrap:anywhere]">{side.text.slice(0, 300)}</span>}</span>
}
