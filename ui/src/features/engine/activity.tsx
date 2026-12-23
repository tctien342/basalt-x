/** Drafting acceptance and the last pauses, as two small tables. */
import { Rows } from "@/components/motion"
import { Meter } from "@/components/ui/meter"
import { Panel, Empty } from "@/components/ui/panel"
import type { Frame } from "@/app/engine"
import { aliasName, ago, clock, duration, fixed, int, percent } from "@/lib/format"
import { causeWord, drafting, pauses } from "./info"

const th = "py-1.5 pr-4 font-normal whitespace-nowrap", td = "num py-1.5 pr-4 whitespace-nowrap"

export function Drafting({ frame }: { frame: Frame }) {
  const d = drafting(frame)
  return (
    <Panel title="Drafting" note={d.rows.length ? `${percent(d.accepted, d.offered)} of guesses were kept in the last ${d.rows.length} requests` : undefined} bodyClassName="px-0 pb-1">
      {d.rows.length === 0 ? <Empty title="No drafting figures yet">They appear after a request that wrote with drafting on.</Empty> : (
        <>
          <p className="px-4 pb-2 text-sm text-pretty text-fg-3">The engine guesses the next tokens and keeps the right ones. The more it keeps, and the more tokens each step writes, the faster the writing.</p>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="text-fg-3"><tr className="border-b border-line"><th className={`${th} pl-4`}>Model</th><th className={`${th} text-right`}>Written</th><th className={`${th} text-right max-sm:hidden`}>Guesses</th><th className={`${th} text-right max-sm:hidden`}>Kept</th><th className={`${th} text-right`}>Share kept</th><th className={`${th} text-right`}>Per step</th><th className={`${th} text-right max-sm:hidden`}>Ended</th></tr></thead>
              <Rows as="tbody" className="divide-y divide-line">
                {d.rows.map((r) => (
                  <tr key={r.id}>
                    <td className="max-w-56 truncate py-1.5 pr-4 pl-4" title={r.model}>{aliasName(r.model, frame.engine.model)}</td>
                    <td className={`${td} text-right`}>{int(r.written)}</td><td className={`${td} text-right text-fg-2 max-sm:hidden`}>{int(r.offered)}</td><td className={`${td} text-right text-fg-2 max-sm:hidden`}>{int(r.accepted)}</td>
                    <td className={`${td} text-right`}><span className="inline-flex items-center gap-2.5"><Meter className="h-1 w-14 max-sm:hidden" total={r.offered} label={`${percent(r.accepted, r.offered)} kept`} parts={[{ label: "Kept", value: r.accepted, className: "bg-ember" }]} />{percent(r.accepted, r.offered)}</span></td><td className={`${td} text-right`}>{fixed(r.step)}</td><td className={`${td} text-right text-fg-3 max-sm:hidden`}>{ago(r.time)}</td>
                  </tr>
                ))}
              </Rows>
            </table>
          </div>
        </>
      )}
    </Panel>
  )
}

export function Pauses({ frame }: { frame: Frame }) {
  const p = pauses(frame)
  if (!p) return null
  return (
    <Panel title="Pauses while writing" note={`${int(p.total)} since the engine started${p.longest ? `, longest ${duration(p.longest / 1000)}` : ""}`} bodyClassName="px-0 pb-1">
      {p.rows.length === 0 ? <Empty title="No pauses">Every slot has had its next tokens in time.</Empty> : (
        <>
          <p className="px-4 pb-2 text-sm text-pretty text-fg-3">A pause is a wait of more than {int(p.bar)} ms between two batches of tokens in one slot.</p>
          <ul aria-label="Why, since the engine started" className="grid gap-x-8 gap-y-2.5 px-4 pt-1 pb-4 sm:grid-cols-2">
            {p.causes.map((c) => (
              <li key={c.word} className="text-sm"><p className="flex justify-between gap-3"><span>{c.word}</span><span className="num text-fg-2">{int(c.n)}</span></p>
                <Meter className="mt-1.5 h-1" total={p.total} label={`${c.word}: ${int(c.n)} of ${int(p.total)}`} parts={[{ label: c.word, value: c.n, className: "bg-warn" }]} /></li>
            ))}
          </ul>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="text-fg-3"><tr className="border-b border-line"><th className={`${th} pl-4`}>Time</th><th className={th}>Slot</th><th className={`${th} text-right`}>Length</th><th className={th}>Why</th></tr></thead>
              <Rows as="tbody" className="divide-y divide-line">
                {p.rows.map((r) => (
                  <tr key={`${r.t}-${r.slot}`}>
                    <td className={`${td} pl-4 text-fg-3`}>{clock(r.t)}</td><td className={td}>{int((r.slot ?? 0) + 1)}</td><td className={`${td} text-right`}>{int(r.gap_ms)} ms</td>
                    <td className="min-w-36 py-1.5 pr-4">{causeWord(r.cause)}</td>
                  </tr>
                ))}
              </Rows>
            </table>
          </div>
        </>
      )}
    </Panel>
  )
}
