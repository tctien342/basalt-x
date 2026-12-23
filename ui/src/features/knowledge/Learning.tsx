/** The learning text: what the model on this server writes from the pages, for a pack to be trained and tested on. */
import { useState } from "react"

import { api } from "@/api/client"
import { Button } from "@/components/ui/button"
import { Field, Input } from "@/components/ui/fields"
import { Modal } from "@/components/ui/overlay"
import { Panel } from "@/components/ui/panel"
import { ago, int } from "@/lib/format"
import type { useDo } from "./bits"
import { authorText, byText, count, learntText, things, type Author, type Learn, type Overview, type PageText, type SourceDetail } from "./domain"

export function Learning({ source: s, overview, run }: { source: SourceDetail; overview: Overview; run: ReturnType<typeof useDo>["run"] }) {
  const [open, setOpen] = useState(false), names = overview.languages ?? {}, l = s.learnt
  const test = l?.test ? Object.values(l.test).reduce((a, b) => a + b, 0) : 0
  return (
    <Panel title="Learning text" actions={s.writing
      ? <Button size="sm" onClick={() => void run("stop it", () => api.knowledge.act(s.id, "stop"))}>Stop writing</Button>
      : <Button size="sm" disabled={!s.version} onClick={() => setOpen(true)}>{s.learn ? "Write again" : "Write learning text"}</Button>}>
      {learntText(s) ? <p role={s.writing ? "status" : undefined} className="num text-sm text-pretty">{learntText(s)[0].toUpperCase() + learntText(s).slice(1)}.</p>
        : <p className="text-sm text-pretty text-fg-3">A model picks facts from the pages, each with the words it rests on, and puts them into sentences and questions. A knowledge pack is trained on them.</p>}
      {l?.v && !s.writing ? (
        <p className="num mt-1 text-sm text-pretty text-fg-3">
          {count(l.rows ?? 0, "sentence")} to learn from and {count(test, "question")} kept for the test{l.test?.update ? `, ${int(l.test.update)} of them on facts where the model still gives the older value` : ""}, in {(l.languages ?? []).map((x) => names[x] ?? x).join(" and ")}. Written {ago(l.at)}{l.by ? ` by ${byText(l.by)}` : ""}.
          {s.learn?.night ? " Written again at night when the source changes." : ""}
        </p>
      ) : null}
      {l?.cut && !s.writing ? <p className="mt-2 text-sm text-warn [overflow-wrap:anywhere]">{count(l.cut.replies, "reply").replace("replys", "replies")} could not be used, so facts may be missing. The last one: {l.cut.last}.</p> : null}
      {l?.error && !s.writing ? <p role="alert" className="mt-2 text-sm text-warn [overflow-wrap:anywhere]">The last writing ended early: {l.error}.</p> : null}
      {open ? <WriteDialog source={s} overview={overview} onClose={() => setOpen(false)} send={(body) => run("start the writing", () => api.knowledge.act(s.id, "write", { ...body }))} /> : null}
    </Panel>
  )
}

const who = (a?: Author | null) => (a ? authorText(a) : "The model on this server")

function WriteDialog({ source: s, overview, onClose, send }: { source: SourceDetail; overview: Overview; onClose(): void; send(body: Learn): Promise<boolean> }) {
  const names = overview.languages ?? {}, range = overview.facts ?? { min: 10, max: 5000, default: 300 }
  const [picked, setPicked] = useState(s.learn?.languages ?? ["en"]), [facts, setFacts] = useState(String(s.learn?.facts ?? range.default)), [night, setNight] = useState(s.learn?.night ?? true), [subject, setSubject] = useState(s.learn?.subject ?? s.subject), [busy, setBusy] = useState(false)
  const n = Number(facts), wrong = !Number.isInteger(n) || n < range.min || n > range.max, path = /[/\\]/.test(subject), ready = !wrong && !path && !!subject.trim() && picked.length > 0 && !busy
  const submit = async () => { setBusy(true); if (await send({ languages: Object.keys(names).filter((k) => picked.includes(k)), facts: n, night, subject: subject.trim() })) onClose(); else setBusy(false) }
  return (
    <Modal open onOpenChange={(o) => { if (!o) onClose() }} title="Write learning text" description={`${who(overview.models?.writer)} reads the ${things(s)}s. Your requests always go first. What is written already is kept.`}
      footer={<><Button onClick={onClose}>Cancel</Button><Button type="submit" form="write-text" variant="primary" disabled={!ready}>Start writing</Button></>}>
      <form id="write-text" className="flex flex-col gap-4" onSubmit={(e) => { e.preventDefault(); if (ready) void submit() }}>
        <Field label="Name of the subject" error={path ? "A name, not a path" : undefined} hint={s.learn && subject.trim() !== s.learn.subject ? "With another name everything is written anew." : "What people call it, such as Next.js. The sentences and questions say this name."}>
          {(c) => <Input {...c} maxLength={60} value={subject} onChange={(e) => setSubject(e.target.value)} />}
        </Field>
        <fieldset>
          <legend className="mb-1.5 text-sm font-medium text-fg-2">Languages</legend>
          <div className="grid grid-cols-2 gap-x-4 gap-y-1.5">
            {Object.entries(names).map(([k, name]) => (
              <label key={k} className="flex items-center gap-2"><input type="checkbox" className="size-4 accent-fg" checked={picked.includes(k)} onChange={(e) => setPicked(e.target.checked ? [...picked, k] : picked.filter((x) => x !== k))} />{name}</label>
            ))}
          </div>
          <p className="mt-1.5 text-sm text-fg-3">What is learned in one language is hardly known in another. Each language takes its own time.</p>
        </fieldset>
        <Field label="Facts at most" error={wrong ? `A whole number from ${int(range.min)} to ${int(range.max)}` : undefined} hint={n > range.default ? `More than ${int(range.default)} facts in one pack has not been shown to work.` : "Spread over the pages."}>
          {(c) => <Input {...c} inputMode="numeric" className="w-32" value={facts} onChange={(e) => setFacts(e.target.value.trim())} />}
        </Field>
        <label className="flex items-center gap-2"><input type="checkbox" className="size-4 accent-fg" checked={night} onChange={(e) => setNight(e.target.checked)} />Write again at night when the source changes</label>
      </form>
    </Modal>
  )
}

export function Facts({ page }: { page: PageText }) {
  return (
    <>
      <ol aria-label="Facts" className="divide-y divide-line">
        {page.facts.map((f, i) => (
          <li key={i} className="py-3 first:pt-0">
            <p className="font-medium text-pretty">{f.fact}</p>
            <blockquote className="mt-1 border-l-2 border-line-strong pl-3 text-sm text-pretty text-fg-2">{f.quote}</blockquote>
            <details className="mt-1.5 text-sm">
              <summary className="cursor-pointer text-fg-3 hover:text-fg">Answer: {f.answer}{f.old ? `, before: ${f.old}` : ""}{f.version ? `, version ${f.version}` : ""}. Show the wordings</summary>
              {f.by ? <p className="mt-1.5 text-fg-3">Written by {byText(f.by)}{f.by.date ? `, ${ago(f.by.date)}` : ""}.</p> : null}
              {Object.entries(f.forms).map(([lang, w]) => (
                <ul key={lang} lang={lang} className="mt-2 list-disc space-y-1 pl-5 text-fg-2">
                  {w ? [...w.statements, ...w.questions, ...(w.chat ?? []), ...w.free].map((t, j) => <li key={j}>{t}</li>) : <li className="text-warn">No usable wording in this language ({lang}), so the fact is left out.</li>}
                </ul>
              ))}
            </details>
          </li>
        ))}
      </ol>
      {page.dropped.length ? (
        <details className="num mt-2 border-t border-line pt-2 text-sm text-fg-3">
          <summary className="cursor-pointer hover:text-fg">{count(page.dropped.length, "fact")} dropped</summary>
          <ul className="mt-1 list-disc space-y-1 pl-5">{page.dropped.map((d, i) => <li key={i}>{d.fact} Dropped because {d.why}.</li>)}</ul>
        </details>
      ) : null}
    </>
  )
}
