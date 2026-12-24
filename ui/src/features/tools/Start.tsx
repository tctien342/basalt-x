/** The first step of a new tool: say what it should do, or take one that works. */
import type { ReactNode } from "react"

import { Button } from "@/components/ui/button"
import { Textarea } from "@/components/ui/fields"
import { Panel } from "@/components/ui/panel"
import { KindBadge } from "./bits"
import type { SystemState } from "./domain"
import { STARTS, type Start } from "./starts"

export function StartView({ wish, setWish, busy, away, system, ask, pick, children }: {
  wish: string; setWish(v: string): void; busy: boolean; /** Why the assistant cannot answer. */ away: string; system: SystemState; ask(): void; /** Null: an empty one. */ pick(start: Start | null): void
  /** What the assistant is at. */ children?: ReactNode
}) {
  return (
    <div className="grid items-start gap-4 lg:grid-cols-[minmax(0,1fr)_22rem] xl:grid-cols-[minmax(0,1fr)_28rem]">
      <div className="flex min-w-0 flex-col gap-4">
        <Panel title={<label htmlFor="wish">What should it do?</label>}>
          <form onSubmit={(e) => { e.preventDefault(); if (wish.trim() && !busy && !away) ask() }}>
            <Textarea id="wish" autoFocus rows={4} readOnly={busy} aria-describedby="wish-note" className="field-sizing-content min-h-28 text-lg" value={wish} onChange={(e) => setWish(e.target.value)}
              placeholder="Look up a project on GitHub and give its newest release: the version, the date and what changed" />
            <div className="mt-3 flex flex-wrap items-center gap-x-4 gap-y-2">
              <Button type="submit" variant="primary" disabled={busy || !!away || !wish.trim()}>Write it for me</Button>
              <p id="wish-note" className="min-w-0 flex-1 basis-60 text-sm text-pretty text-fg-3">{away ? <span className="text-warn">The assistant is away (engine: {away}). Begin with one that works; an empty one takes over your words.</span>
                : "The assistant writes the whole tool. You look at it, try it and save it."}</p>
            </div>
          </form>
        </Panel>
        {children}
      </div>
      <Panel title="Or begin with one that works" bodyClassName="px-2 pb-2">
        <ul>
          {STARTS.map((s) => {
            const off = s.tool.kind === "system" && !system.ready
            return (
              <li key={s.id}>
                <button type="button" disabled={off || busy} onClick={() => pick(s)} className="w-full rounded-md px-2 py-2.5 text-left transition-colors hover:bg-raised disabled:opacity-45 disabled:hover:bg-transparent">
                  <span className="flex items-center justify-between gap-3 font-medium">{s.title}<KindBadge kind={s.tool.kind} /></span>
                  <span className="mt-0.5 block text-sm text-pretty text-fg-3">{s.does}</span>
                </button>
              </li>
            )
          })}
          <li><button type="button" disabled={busy} onClick={() => pick(null)} className="w-full rounded-md px-2 py-2.5 text-left font-medium transition-colors hover:bg-raised disabled:opacity-45">Empty</button></li>
        </ul>
        {system.ready ? null : <p className="px-2 pt-1 pb-2 text-sm text-pretty text-warn">System tools cannot run here: {system.why ?? "the server does not say why"}</p>}
      </Panel>
    </div>
  )
}
