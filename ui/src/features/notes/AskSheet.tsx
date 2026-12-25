import { useRef, useState } from "react"
import { Link } from "react-router"
import { IconChevronRight } from "@tabler/icons-react"

import type { NoteSearch } from "@/api/types"
import { Button } from "@/components/ui/button"
import { Textarea } from "@/components/ui/fields"
import { Sheet } from "@/components/ui/overlay"
import { ErrorNote, Skeleton } from "@/components/ui/panel"
import { WhoDoes } from "@/features/engine/helper-panel"
import { Chips } from "./List"
import { message } from "./data"
import { catLabel, plural } from "./model"
import { useNotes } from "./space"

/** A question in plain words: somebody (a job chosen on the Engine page) searches in several ways, and what they searched stands folded below. */
export function AskSheet({ open, onOpenChange, href }: { open: boolean; onOpenChange(open: boolean): void; href(ref: string): string }) {
  const notes = useNotes()
  const [text, setText] = useState(""), [got, setGot] = useState<NoteSearch | null>(null), [error, setError] = useState(""), [busy, setBusy] = useState(false)
  const last = useRef(0)
  const ask = async () => {
    const mine = ++last.current
    setBusy(true); setError(""); setGot(null)
    try { const out = await notes.search({ question: text.trim() }); if (mine === last.current) setGot(out) } catch (e) { if (mine === last.current) setError(message(e)) } finally { if (mine === last.current) setBusy(false) }
  }
  return (
    <Sheet open={open} onOpenChange={onOpenChange} title="Ask the notes" description="Ask in your own words. The words of a note need not be in it." className="max-w-140">
      <form className="flex flex-col items-start gap-2" onSubmit={(e) => { e.preventDefault(); if (text.trim() && !busy) void ask() }}>
        <Textarea autoFocus aria-label="Question" maxLength={1000} rows={2} value={text} onChange={(e) => setText(e.target.value)}
          onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) { e.preventDefault(); e.currentTarget.form?.requestSubmit() } }} />
        <Button type="submit" variant="primary" disabled={!text.trim() || busy}>{busy ? "Searching…" : "Find notes"}</Button>
      </form>
      <div className="mt-2"><WhoDoes jobs={["notes-search"]} /></div>
      {error ? <div className="mt-4"><ErrorNote>The notes could not be searched: {error}</ErrorNote></div> : null}
      {busy ? <Skeleton className="mt-4 h-24" /> : null}
      {got ? (
        <div className="mt-5">
          <h3 role="status" className="font-semibold">{got.notes.length ? `${plural(got.notes.length, "note")}, best first` : "No note answers this"}</h3>
          {got.plain ? <p className="text-sm text-pretty text-fg-3">This is what the ordinary search finds: {got.plain}.</p> : null}
          <ul aria-label="Notes found" className="mt-2 divide-y divide-line border-y border-line empty:hidden">
            {got.notes.map((n) => (
              <li key={n.id} className="py-3">
                <Link to={href(n.id!)} onClick={() => onOpenChange(false)} className="rounded-sm font-medium break-words underline-offset-3 hover:underline">{n.title || "(untitled)"}</Link>
                <p className="mt-0.5 text-sm break-words whitespace-pre-line text-fg-2">{n.text}</p>
                <p className="mt-1 flex flex-wrap items-center gap-x-2.5"><Chips kind={n.kind} tags={n.tags} /><span className="text-sm text-fg-3">in {catLabel(n.category)}</span></p>
              </li>
            ))}
          </ul>
          <details className="group mt-3 text-sm">
            <summary className="flex list-none items-center gap-1.5 rounded-sm text-fg-2 hover:text-fg [&::-webkit-details-marker]:hidden">
              <IconChevronRight aria-hidden="true" className="size-4 shrink-0 text-fg-3 transition-transform group-open:rotate-90" />
              <span className="num">{`${got.rounds.length} ${got.rounds.length === 1 ? "search" : "searches"}`} in {got.seconds} s</span>
            </summary>
            <ol className="mt-1.5 flex flex-col gap-2 pl-5.5 text-fg-2">
              {got.rounds.map((r, i) => (
                <li key={i} className="[overflow-wrap:anywhere]">
                  {i ? r.queries.map((q) => `“${q}”`).join(", ") : "Your question"}{[r.category && ` in ${catLabel(r.category)}`, r.kind && `, kind ${r.kind}`, r.tag && `, #${r.tag}`].filter(Boolean).join("")}
                  <span className="block text-fg-3">{r.found.length ? `Found ${r.found.join(", ")}` : "Found nothing"}</span>
                </li>
              ))}
            </ol>
          </details>
        </div>
      ) : null}
    </Sheet>
  )
}
