/** What the server checked, the ones that stop first: what breaks, what was expected and what came, and the way to the line. */
import { IconArrowRight, IconBook2, IconChevronRight, IconWand } from "@tabler/icons-react"

import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Empty, ErrorNote, Skeleton } from "@/components/ui/panel"
import { errorText } from "@/features/models/domain"
import { inOrder, type Check, type Checked } from "./domain"
import { visible } from "./turns"
import type { Answer } from "./useLatest"

export function Checks({ got, stale, goTo, fix, read, look }: { got: Answer<Checked>; /** The text was changed since. */ stale: boolean; goTo(line: number, column?: number): void; /** null: the text cannot be changed. */ fix: ((hint: number) => void) | null; read(word: string): void; look(sample: string): void }) {
  const c = got.value
  if (!c) return got.error ? <ErrorNote>The check did not run: {errorText(got.error)}</ErrorNote> : <div aria-busy="true" className="grid gap-2"><Skeleton className="h-16" /><Skeleton className="h-16" /></div>
  const list = inOrder(c.checks), bad = list.filter((x) => x.level !== "ok"), good = list.filter((x) => x.level === "ok")
  return (
    <div className="flex flex-col gap-4">
      <p role="status" className="text-sm text-fg-3">{stale || got.busy ? "Checking what was typed…" : c.error ? "It cannot be read yet, so nothing else was checked." : bad.length ? `${bad.length} of ${list.length} checks have something to say.` : list.length ? `All ${list.length} checks pass.` : ""}</p>
      {got.error ? <ErrorNote>The last check did not run: {errorText(got.error)}</ErrorNote> : null}
      {c.error ? <ErrorNote action={c.error.line ? <Button size="sm" onClick={() => goTo(c.error!.line!, c.error!.column ?? 1)}>Go to line {c.error.line}</Button> : undefined}>{c.error.message}</ErrorNote> : null}
      {c.hints.length ? (
        <section aria-label="Suggestions"><h3 className="mb-1 font-medium">Suggestions</h3>
          <ul className="divide-y divide-line">{c.hints.map((h, i) => (
            <li key={i} className="flex flex-wrap items-center gap-x-3 gap-y-1.5 py-2 text-sm"><span className="min-w-0 flex-1 basis-56 text-pretty">{h.message}</span>
              <span className="flex flex-wrap gap-1.5">{h.fix && fix ? <Button size="sm" disabled={stale} onClick={() => fix(i)}><IconWand />{h.fix.label}</Button> : null}<Button size="sm" variant="ghost" onClick={() => goTo(h.line, h.column)}>Line {h.line}</Button></span></li>
          ))}</ul>
        </section>
      ) : null}
      {bad.length ? <ul className="flex flex-col divide-y divide-line" aria-label="Checks that found something">{bad.map((x) => <li key={x.id} className="py-3 first:pt-0"><Found x={x} goTo={goTo} read={read} look={look} /></li>)}</ul> : null}
      {good.length ? (
        <details open={!bad.length && !c.error} className="group">
          <summary className="flex min-h-7 list-none items-center gap-1.5 rounded-sm text-sm text-fg-3 hover:text-fg [&::-webkit-details-marker]:hidden"><IconChevronRight aria-hidden="true" className="size-4 transition-transform group-open:rotate-90" />{good.length} {good.length === 1 ? "check passes" : "checks pass"}</summary>
          <ul className="divide-y divide-line pt-1">{good.map((x) => <li key={x.id} className="flex items-center gap-2 py-1 text-sm"><Badge tone="ok">Passes</Badge><span className="min-w-0 flex-1 text-fg-2">{x.title}</span><Button size="sm" variant="ghost" aria-label={`Read about it: ${x.title}`} onClick={() => read(`check ${x.id}`)}><IconBook2 /></Button></li>)}</ul>
        </details>
      ) : null}
      {!list.length && !c.error ? <Empty className="py-6" title="Nothing was checked">The server gave no checks for this text.</Empty> : null}
    </div>
  )
}

function Found({ x, goTo, read, look }: { x: Check; goTo(line: number): void; read(word: string): void; look(sample: string): void }) {
  return (
    <div className="flex flex-col gap-2">
      <div className="flex items-start gap-2"><Badge tone={x.level === "stop" ? "err" : "warn"} className="mt-0.5">{x.level === "stop" ? "Stops it" : "Warning"}</Badge><h3 className="min-w-0 font-medium text-pretty">{x.title}</h3></div>
      {x.detail ? <p className="text-sm text-pretty text-fg-2">{x.detail}</p> : null}
      {x.expected !== null || x.got !== null ? <div className="grid gap-2 sm:grid-cols-2"><Side title="Expected" text={x.expected ?? ""} other={x.got ?? ""} /><Side title="Got" text={x.got ?? ""} other={x.expected ?? ""} bad /></div> : null}
      <div className="flex flex-wrap gap-1.5">
        {x.line ? <Button size="sm" onClick={() => goTo(x.line!)}><IconArrowRight />Go to line {x.line}</Button> : null}
        {x.sample ? <Button size="sm" variant="ghost" onClick={() => look(x.sample!)}>See it in the preview</Button> : null}
        <Button size="sm" variant="ghost" onClick={() => read(`check ${x.id}`)}><IconBook2 />How to mend it</Button>
      </div>
    </div>
  )
}
/** From where the two part, the text stands out. */
function Side({ title, text, other, bad = false }: { title: string; text: string; other: string; bad?: boolean }) {
  let same = 0
  while (same < text.length && text[same] === other[same]) same++
  return <div className="min-w-0"><h4 className="mb-1 text-sm text-fg-3">{title}</h4><pre tabIndex={0} aria-label={title} className="max-h-56 overflow-auto rounded-md border border-line bg-bg px-2.5 py-1.5 font-mono text-sm leading-6 whitespace-pre-wrap text-fg-3 [overflow-wrap:anywhere]">{visible(text.slice(0, same))}<span className={bad ? "text-err" : "text-ok"}>{visible(text.slice(same))}</span></pre></div>
}
