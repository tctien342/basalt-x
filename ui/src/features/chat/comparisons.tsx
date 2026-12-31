/** The comparisons of a call under its line: to whom, how far, and a link to each. They run on the server, so this only looks. */
import { Link } from "react-router"

import { url } from "@/api/endpoints"
import { Status, type Tone } from "@/components/ui/badge"
import { Meter } from "@/components/ui/meter"
import { usePoll } from "@/lib/usePoll"
import { COMPARE_WHY, errText, http, isObj, type Obj } from "./tools"

/** The calls that have them under their line. */
export const COMPARED: ReadonlySet<string> = new Set(["add_comparisons", "read_comparison", "control_comparison"])
export const comparedIds = (result: Obj): string[] => (Array.isArray(result.added) ? result.added.filter(isObj).map((x) => String(x.id)) : typeof result.id === "string" && result.action !== "delete" ? [result.id] : [])

interface Row { id: string; title: string; state: string; why?: string | null; place?: number | null; repeats: number; error?: string | null; columns: { model: string; effort?: string | null; display?: string }[]; counts: Record<string, number>; /** Of pages and drawings. */ checked?: { at_once: number; mended: number; faulty: number; partly?: number; no_browser: number } | null }
const OVER = new Set(["done", "stopped"])
/** Those that are over: they are looked at once a minute, as an answer may be asked again on their page. */
const resting = new Set<string>()
const TIMES = ["", "", ", twice each", ", three times each"]

function stateOf({ state, why, place, counts }: Row): { tone: Tone; live?: boolean; text: string } {
  const some = `${counts.done ?? 0} of ${counts.all ?? 0} answers`, failed = counts.failed ? `, ${counts.failed} failed` : ""
  if (state === "done") return { tone: counts.failed ? "warn" : "ok", text: counts.failed ? `${some}${failed}` : "Done" }
  if (state === "stopped") return { tone: "neutral", text: `Stopped, ${some}` }
  if (state === "queued") return { tone: "neutral", text: why === "queue" || !why ? `Place ${place ?? 1} in the queue` : why === "hand" ? "The queue is paused" : (COMPARE_WHY[why] ?? "Waits").replace(/^./, (x) => x.toUpperCase()) }
  if (state === "paused") return { tone: "warn", text: `${why === "request" ? "Stands still for a request" : "Paused"}, ${some}` }
  return { tone: "ember", live: true, text: why === "engine" || why === "busy" || why === "limit" ? COMPARE_WHY[why].replace(/^./, (x) => x.toUpperCase()) : `${some}${failed}` }
}

const whoOf = (r: Row) => `${r.columns.map((c) => `${c.display || c.model}${c.effort ? ` (${c.effort})` : ""}`).join(", ")}${TIMES[r.repeats] ?? ""}`
const checkOf = ({ checked: c }: Row) => (c ? [c.at_once && `${c.at_once} sound at once`, c.mended && `${c.mended} sound after retries`, c.faulty && `${c.faulty} still faulty`, c.partly && `${c.partly} not fully checked`, c.no_browser && `${c.no_browser} not checked in a browser`].filter(Boolean).join(", ") : "")

export function Comparisons({ ids }: { ids: string[] }) {
  const all = ids.join(",")
  const { data, error } = usePoll(`chat-comparisons:${all}`, async (): Promise<Row[]> => {
    const r = await http(url.comparisons.list({ ids: all }))
    if (!r.ok) throw new Error(errText(r.data) || `The engine answered ${r.status}.`)
    const rows = isObj(r.data) && Array.isArray(r.data.comparisons) ? (r.data.comparisons as Row[]) : []
    if (rows.every((x) => OVER.has(x.state))) resting.add(all)
    else resting.delete(all)
    return rows
  }, { intervalMs: () => (resting.has(all) ? 60_000 : 3000), active: ids.length > 0 })
  if (!ids.length) return null
  if (!data) return error ? <p className="pl-6 text-sm text-fg-3">Their progress cannot be read: {(error as Error).message}</p> : <p className="pl-6 text-sm text-fg-3">Reading their progress…</p>
  const gone = ids.length - data.length, same = data.length > 1 && new Set(data.map(whoOf)).size === 1
  return (
    <div className="my-1.5 ml-6">
      {same ? <p className="mb-1 text-sm text-fg-3 [overflow-wrap:anywhere]">{whoOf(data[0])}</p> : null}
      <ul aria-label="Comparisons" className="divide-y divide-line rounded-md border border-line px-3">
        {data.map((r) => {
          const now = stateOf(r), check = checkOf(r), over = (r.counts.done ?? 0) + (r.counts.failed ?? 0) + (r.counts.stopped ?? 0)
          return (
            <li key={r.id} className="grid gap-x-4 gap-y-0.5 py-2 sm:grid-cols-[minmax(0,1fr)_auto]">
              <Link to={`/compare/${encodeURIComponent(r.id)}`} className="min-w-0 truncate rounded-sm text-fg underline decoration-line-strong underline-offset-3 hover:decoration-fg">{r.title}</Link>
              <Status tone={now.tone} live={now.live} className="num text-sm text-fg-2 sm:justify-self-end">{now.text}</Status>
              {same ? null : <p className="min-w-0 text-sm text-fg-3 [overflow-wrap:anywhere] sm:col-span-2">{whoOf(r)}</p>}
              {check ? <p className="num min-w-0 text-sm text-fg-2 sm:col-span-2">{check}</p> : null}
              {r.error ? <p className="min-w-0 text-sm text-err [overflow-wrap:anywhere] sm:col-span-2">{r.error}</p> : null}
              {r.state === "running" || r.state === "paused" ? <Meter className="mt-1 sm:col-span-2" live={r.state === "running"} label={`${over} of ${r.counts.all} answers over`} total={r.counts.all ?? 0} parts={[{ label: "Over", value: over, className: "bg-ember" }]} /> : null}
            </li>
          )
        })}
        {gone > 0 ? <li className="py-2 text-sm text-fg-3">{gone === 1 ? "One was deleted." : `${gone} were deleted.`}</li> : null}
      </ul>
      {data.some((r) => !OVER.has(r.state)) ? <p className="mt-1 text-sm text-fg-3">They run on the server: you can close the chat.</p> : null}
    </div>
  )
}
