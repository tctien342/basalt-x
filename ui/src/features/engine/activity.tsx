/** How well the engine guesses ahead and when a slot had to wait: a picture of each, and its figures in a table. */
import type { ReactNode } from "react"

import type { Frame } from "@/app/engine"
import type { Pause } from "@/app/pause-log"
import { Roll, Rows } from "@/components/motion"
import { niceTop } from "@/components/ui/chart"
import { Columns } from "@/components/ui/columns"
import { Legend, Meter } from "@/components/ui/meter"
import { Panel, Empty } from "@/components/ui/panel"
import { aliasName, ago, clock, duration, fixed, int, percent } from "@/lib/format"
import { slotBg, slotName } from "@/lib/slots"
import { byPlace, causeWord, drafting, pauses, slotsText } from "./info"
import { Fold } from "./settings-fields"

const th = "py-1.5 pr-4 font-normal whitespace-nowrap", td = "num py-1.5 pr-4 whitespace-nowrap"

function Table({ title, head, children }: { title: string; head: ReactNode; children: ReactNode }) {
  return (
    <Fold title={title}>
      <div className="overflow-x-auto">
        <table className="w-full text-left text-sm"><thead className="text-fg-3"><tr className="border-b border-line">{head}</tr></thead><Rows as="tbody" className="divide-y divide-line">{children}</Rows></table>
      </div>
    </Fold>
  )
}

export function Drafting({ frame }: { frame: Frame }) {
  const d = drafting(frame, 24), place = byPlace(frame), steps = d.rows.filter((r) => r.step !== null), step = steps.length ? steps.reduce((n, r) => n + r.step!, 0) / steps.length : null
  const name = (id: string) => aliasName(id, frame.engine.model)
  return (
    <Panel title="Drafting" note={d.rows.length ? `The last ${d.rows.length === 1 ? "request" : `${d.rows.length} requests`}` : undefined} signal={d.rows[0]?.id} light="var(--ember)">
      {d.rows.length === 0 ? <Empty title="No drafting figures yet">They appear after a request that wrote with drafting on.</Empty> : (
        <>
          <p className="max-w-3xl text-sm text-pretty text-fg-3">The engine guesses the next tokens and keeps the right ones. The more it keeps, the more tokens each step writes, and the faster the writing.</p>
          <dl className="mt-3 flex flex-wrap gap-x-10 gap-y-3">
            <div><dt className="text-sm text-fg-2">Guesses kept</dt><dd className="mt-0.5 text-3xl font-semibold tracking-tight text-ember"><Roll>{percent(d.accepted, d.offered)}</Roll></dd></div>
            <div><dt className="text-sm text-fg-2">Written in a step</dt><dd className="mt-0.5 text-3xl font-semibold tracking-tight"><Roll>{fixed(step)}</Roll><span className="ml-1.5 text-base font-normal tracking-normal text-fg-3">tokens</span></dd></div>
          </dl>
          <div className="mt-5 grid gap-x-8 gap-y-5 md:grid-cols-[minmax(0,2fr)_minmax(0,1fr)]">
            <figure className="min-w-0">
              <figcaption className="mb-2 flex justify-between text-sm text-fg-2"><span>Kept in each request</span><span className="text-fg-3">newest at the right</span></figcaption>
              <Columns label="Share of guesses kept, by request" items={d.rows.toReversed().map((r) => ({ key: r.id, value: r.accepted / r.offered, says: `${name(r.model)}: ${percent(r.accepted, r.offered)} kept, ${fixed(r.step)} tokens a step, ${ago(r.time)}` }))} />
            </figure>
            {place.length ? (
              <figure className="min-w-0">
                <figcaption className="mb-2 text-sm text-fg-2">Kept by place in the step</figcaption>
                <Columns label="Share of guesses kept, by their place in the step" items={place.map((v, i) => ({ key: String(i), value: v, label: i + 1, says: `Guess ${i + 1}: kept ${percent(v, 1)} of the time`, className: "bg-ember/70" }))} />
              </figure>
            ) : null}
          </div>
          <Table title="Every request in figures" head={<><th className={th}>Model</th><th className={`${th} text-right`}>Written</th><th className={`${th} text-right max-sm:hidden`}>Guesses</th><th className={`${th} text-right max-sm:hidden`}>Kept</th><th className={`${th} text-right`}>Share kept</th><th className={`${th} text-right`}>Per step</th><th className={`${th} text-right max-sm:hidden`}>Ended</th></>}>
            {d.rows.map((r) => (
              <tr key={r.id}>
                <td className="max-w-56 truncate py-1.5 pr-4" title={r.model}>{name(r.model)}</td>
                <td className={`${td} text-right`}>{int(r.written)}</td><td className={`${td} text-right text-fg-2 max-sm:hidden`}>{int(r.offered)}</td><td className={`${td} text-right text-fg-2 max-sm:hidden`}>{int(r.accepted)}</td>
                <td className={`${td} text-right`}>{percent(r.accepted, r.offered)}</td><td className={`${td} text-right`}>{fixed(r.step)}</td><td className={`${td} text-right text-fg-3 max-sm:hidden`}>{ago(r.time)}</td>
              </tr>
            ))}
          </Table>
        </>
      )}
    </Panel>
  )
}

export function Pauses({ frame }: { frame: Frame }) {
  const p = pauses(frame)
  if (!p) return null
  const { rows } = p, system = frame.slots?.findIndex((s) => s.system), top = niceTop(Math.max(0, ...rows.map((r) => r.ms))), colour = (s: number) => slotBg(s, s === system)
  const slots = [...new Set(rows.flatMap((r) => r.slots))].sort((a, b) => a - b), who = (r: Pause) => slotsText(r.slots, system)
  return (
    <Panel title="Pauses while writing" note={`${int(p.total)} since the engine started, counted once for each slot${p.longest ? `, longest ${duration(p.longest / 1000)}` : ""}`} signal={p.tight ? undefined : p.total} light="var(--warn)">
      {p.total === 0 ? <Empty title="No pauses">Every slot has had its next tokens in time.</Empty> : (
        <>
          <p className="max-w-3xl text-sm text-pretty text-fg-3">A pause is a wait of more than {int(p.bar)} ms between two batches of tokens in one slot.{p.tight ? " With several slots at work nearly every normal step takes longer than that, so most of these are no fault." : ""}</p>
          {rows.length ? (
            <figure className="mt-4">
              <figcaption className="mb-2 flex flex-wrap justify-between gap-x-4 gap-y-1 text-sm text-fg-2"><span>{rows.length === 1 ? "The last one" : `The last ${rows.length}`}, by length <span className="text-fg-3">newest at the right</span></span><Legend items={slots.map((s) => ({ label: slotName(s, s === system), className: colour(s) }))} /></figcaption>
              <div className="flex gap-2">
                <Columns label="Pauses by length" className="min-w-0 flex-1" items={rows.map((r) => ({ key: r.key, value: r.ms / top, parts: r.slots.map(colour), says: `${who(r)} waited ${int(r.ms)} ms at ${clock(r.t)}: ${causeWord(r.cause).toLowerCase()}` }))} />
                <div aria-hidden="true" className="num flex h-24 w-12 flex-col justify-between text-xs leading-none text-fg-3"><span>{duration(top / 1000)}</span><span>{duration(top / 2000)}</span><span>0</span></div>
              </div>
            </figure>
          ) : null}
          <ul aria-label="Why, since the engine started" className="mt-4 grid gap-x-8 gap-y-2.5 sm:grid-cols-2">
            {p.causes.map((c) => (
              <li key={c.word} className="text-sm"><p className="flex justify-between gap-3"><span>{c.word}</span><span className="num text-fg-2">{int(c.n)}</span></p>
                <Meter className="mt-1.5 h-1" total={p.total} label={`${c.word}: ${int(c.n)} of ${int(p.total)}`} parts={[{ label: c.word, value: c.n, className: p.tight ? "bg-fg-3" : "bg-warn" }]} /></li>
            ))}
          </ul>
          {rows.length ? (
            <Table title="These pauses in figures" head={<><th className={th}>Time</th><th className={th}>Who waited</th><th className={`${th} text-right`}>Length</th><th className={th}>Why</th></>}>
              {rows.toReversed().map((r) => (
                <tr key={r.key}>
                  <td className={`${td} text-fg-3`}>{clock(r.t)}</td><td className={td}>{who(r)}</td><td className={`${td} text-right`}>{int(r.ms)} ms</td>
                  <td className="min-w-36 py-1.5 pr-4">{causeWord(r.cause)}</td>
                </tr>
              ))}
            </Table>
          ) : null}
        </>
      )}
    </Panel>
  )
}
