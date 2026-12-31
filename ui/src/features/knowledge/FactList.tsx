/** All facts found in a source, by what becomes of them, for the owner to pin, put right or drop. Changes count from the next writing on. */
import { useEffect, useState } from "react"

import { api } from "@/api/client"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Field, Input, Textarea } from "@/components/ui/fields"
import { Modal } from "@/components/ui/overlay"
import { ErrorNote, Panel, Skeleton } from "@/components/ui/panel"
import { Segmented } from "@/components/ui/segmented"
import { errorText } from "@/features/models/domain"
import { fieldErrors } from "@/features/train/domain"
import { ago, int } from "@/lib/format"
import { useNow } from "@/lib/useNow"
import { usePoll } from "@/lib/usePoll"
import type { useDo } from "./bits"
import { byText, type FactRow, type FactsAnswer, type FactState, type SourceDetail } from "./domain"

const STATES: { value: FactState; label: string; about: string }[] = [
  { value: "in", label: "In the pack", about: "Best first. A pinned fact is taken in before all others." },
  { value: "look", label: "To look at", about: "The writer and the checker disagree, two facts contradict each other, or no questions could be written for one. None of these is trained until you say that it holds." },
  { value: "refused", label: "Refused", about: "The model that is to learn them found these not worth learning, or not true by themselves. Say of one that it holds, and it goes into the pack." },
  { value: "weak", label: "Weak name", about: "The model does not know these, but a pack would not find them reliably: it wakes at the name a fact is about. A name must be long enough, must not stand all over the pages, and holds one fact. Pin one to train it all the same." },
  { value: "left", label: "Did not fit", about: "Good facts for which there was no room, best first." },
  { value: "known", label: "Known", about: "The model answers these without a pack. Some are asked in the test, to see that they stay right." },
  { value: "same", label: "Repeated", about: "These say the same as another fact." },
  { value: "dropped", label: "Dropped", about: "You took these out." },
]
const STEP = 100         // as many as the server gives at once

export function FactList({ source: s, run }: { source: SourceDetail; run: ReturnType<typeof useDo>["run"] }) {
  const [picked, setState] = useState<FactState | null>(null), [start, setStart] = useState(0), [editing, setEditing] = useState<FactRow | null>(null), now = useNow(10)
  // none for the pack: the tab with the most of them tells why
  const l = s.learnt, why = ([["weak", l?.weak], ["refused", l?.refused], ["known", l?.known], ["look", l?.out]] as const).reduce((a, x) => ((x[1] ?? 0) > (a[1] ?? 0) ? x : a))
  const state: FactState = picked ?? (l?.facts || !why[1] ? "in" : why[0])
  const feed = usePoll(`knowledge-facts-${s.id}`, async () => (await api.knowledge.facts(s.id, state, start)) as FactsAnswer, { key: `${state}-${start}-${s.learnt?.at ?? 0}`, intervalMs: 60_000 })
  // the list opens where facts are, whatever the text was written from
  const some = feed.data?.counts, most = some && !picked && !some[state] ? STATES.reduce((a, x) => ((some[x.value] ?? 0) > (some[a] ?? 0) ? x.value : a), state) : state
  useEffect(() => { if (most !== state) setState(most) }, [most, state])
  if (!s.learnt?.v || s.writing) return null
  const { counts = {}, facts = [] } = feed.data ?? {}, total = counts[state] ?? 0, here = STATES.find((x) => x.value === state)!
  const change = async (f: FactRow, what: string, body: Record<string, unknown>, done: string) => { await run(what, () => api.knowledge.act(s.id, "fact", { sha: f.sha, ident: f.ident, ...body }), done); feed.refresh() }
  return (
    <Panel title="Facts" note="Changes are taken in when the learning text is written again">
      <Segmented<FactState> label="Which facts" value={state} onChange={(v) => { setState(v); setStart(0) }} options={STATES.map(({ value, label }) => ({ value, label, count: counts[value] ?? 0 }))} />
      <p className="mt-2 text-sm text-pretty text-fg-3">{here.about}</p>
      {!feed.data ? feed.error ? <ErrorNote action={<Button size="sm" onClick={feed.refresh}>Try again</Button>}>Could not load the facts: {errorText(feed.error)}</ErrorNote> : <Skeleton className="mt-3 h-40" /> : (
        <ul aria-label={here.label} className="mt-1 divide-y divide-line">
          {facts.map((f) => (
            <li key={`${f.sha}-${f.ident}`} className="py-3">
              <p className="font-medium text-pretty [overflow-wrap:anywhere]">{f.fact} {f.pin ? <Badge>Pinned</Badge> : null}</p>
              {f.why ? <p className="mt-0.5 text-sm text-pretty text-warn [overflow-wrap:anywhere]">{f.why[0].toUpperCase() + f.why.slice(1)}.</p> : null}
              <blockquote className="mt-1 border-l-2 border-line-strong pl-3 text-sm text-pretty whitespace-pre-wrap text-fg-2 [overflow-wrap:anywhere]">{f.quote}</blockquote>
              <p className="mt-1 text-sm text-fg-3 [overflow-wrap:anywhere]">
                {f.subject ? `About: ${f.subject}. ` : ""}Answer: {f.answer}{f.old ? `, before: ${f.old}` : ""}. {f.url ? <a href={f.url} target="_blank" rel="noopener noreferrer" className="underline underline-offset-3">{f.page}</a> : f.page}. {f.edited ? `Put right by you ${ago(f.edited, now)}.` : f.by ? `Found by ${byText(f.by, "reader")}.` : ""}{f.answered ? ` Your script had it from ${f.answered}.` : ""}
              </p>
              <div className="mt-1.5 flex flex-wrap gap-1.5">
                {state === "look" || state === "refused" ? <Button size="sm" onClick={() => void change(f, "take it", { do: "take" }, "It goes into the pack")}>It holds</Button>
                  : f.pin ? <Button size="sm" onClick={() => void change(f, "unpin it", { do: "unpin" }, "Unpinned")}>Unpin</Button>
                    : <Button size="sm" onClick={() => void change(f, "pin it", { do: "pin" }, "Pinned")}>{state === "dropped" ? "Take back and pin" : "Pin"}</Button>}
                <Button size="sm" variant="ghost" onClick={() => setEditing(f)}>Edit</Button>
                {state === "dropped" ? null : <Button size="sm" variant="ghost" onClick={() => void change(f, "drop it", { do: "drop" }, "Dropped")}>Drop</Button>}
              </div>
            </li>
          ))}
          {facts.length ? null : <li className="py-3 text-sm text-fg-3">None.</li>}
        </ul>
      )}
      {total > STEP ? (
        <p className="num mt-2 flex items-center gap-2 text-sm text-fg-3">{int(start + 1)} to {int(Math.min(total, start + STEP))} of {int(total)}
          <Button size="sm" disabled={!start} onClick={() => setStart(start - STEP)}>Back</Button><Button size="sm" disabled={start + STEP >= total} onClick={() => setStart(start + STEP)}>Next</Button></p>
      ) : null}
      {editing ? <EditFact fact={editing} onClose={() => setEditing(null)} save={async (body) => { await api.knowledge.act(s.id, "fact", { sha: editing.sha, ident: editing.ident, do: "edit", ...body }); feed.refresh() }} /> : null}
    </Panel>
  )
}

function EditFact({ fact: f, onClose, save }: { fact: FactRow; onClose(): void; save(body: { fact: string; answer: string }): Promise<void> }) {
  const [text, setText] = useState(f.fact), [answer, setAnswer] = useState(f.answer), [error, setError] = useState(""), [busy, setBusy] = useState(false)
  const submit = async () => {
    setBusy(true); setError("")
    try { await save({ fact: text.trim(), answer: answer.trim() }); onClose() } catch (e) { setError(Object.values(fieldErrors(e))[0] ?? errorText(e)); setBusy(false) }
  }
  return (
    <Modal size="medium" open onOpenChange={(o) => { if (!o) onClose() }} title="Edit fact" description="Its sentences and questions are written anew from this."
      footer={<><Button onClick={onClose}>Cancel</Button><Button type="submit" form="edit-fact" variant="primary" disabled={busy || !text.trim() || !answer.trim()}>Save fact</Button></>}>
      <form id="edit-fact" className="flex flex-col gap-4" onSubmit={(e) => { e.preventDefault(); void submit() }}>
        <blockquote className="border-l-2 border-line-strong pl-3 text-sm whitespace-pre-wrap text-fg-2 [overflow-wrap:anywhere]">{f.quote}</blockquote>
        <Field label="Fact" error={error || undefined} hint="One sentence that is true by itself, with the name of the product, of the thing it is about, and the answer in it.">{(c) => <Textarea {...c} rows={3} maxLength={600} value={text} onChange={(e) => setText(e.target.value)} />}</Field>
        <Field label="Answer" hint="As it stands in the line above.">{(c) => <Input {...c} maxLength={60} value={answer} onChange={(e) => setAnswer(e.target.value)} />}</Field>
      </form>
    </Modal>
  )
}
