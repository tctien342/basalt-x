/** The learning text: what the model on this server writes from the pages, for a pack to be trained and tested on. */
import { useState } from "react"
import { Link } from "react-router"

import { api } from "@/api/client"
import { Button } from "@/components/ui/button"
import { Field, Input, Switch } from "@/components/ui/fields"
import { Modal } from "@/components/ui/overlay"
import { Panel } from "@/components/ui/panel"
import { ago, duration, int } from "@/lib/format"
import { Names, type useDo } from "./bits"
import { byText, choiceText, chosenText, count, doneBy, isRows, learntText, things, type Learn, type Overview, type PageText, type SourceDetail } from "./domain"

const LEFT_SHOWN = 50

export function Learning({ source: s, overview, run }: { source: SourceDetail; overview: Overview; run: ReturnType<typeof useDo>["run"] }) {
  const [open, setOpen] = useState(false), [training, setTraining] = useState(false), names = overview.languages ?? {}, l = s.learnt
  const test = l?.test ? Object.values(l.test).reduce((a, b) => a + b, 0) : 0
  return (
    <Panel title="Learning text" actions={s.writing
      ? <>{s.writing.auto ? <Button size="sm" onClick={() => setOpen(true)}>Change</Button> : null}<Button size="sm" onClick={() => void run("stop it", () => api.knowledge.act(s.id, "stop"))}>Stop writing</Button></>
      : <><Button size="sm" disabled={!s.version} onClick={() => setOpen(true)}>{s.learn && l?.v ? "Write again" : "Write learning text"}</Button>
        {s.pack && !s.pack.why && !underWay(s) ? <Button size="sm" variant="primary" onClick={() => setTraining(true)}>Train a pack</Button> : null}</>}>
      {learntText(s) ? <p role={s.writing ? "status" : undefined} className="num text-sm text-pretty">{learntText(s)[0].toUpperCase() + learntText(s).slice(1)}.</p>
        : <p className="text-sm text-pretty text-fg-3">{isRows(s) ? "The rows are the facts. What the model knows already is left out, and a model asks for the rest in other words, unless the dataset does so itself." : `A model picks facts from the ${things(s)}s, each with the words it rests on, and puts them into sentences and questions.`} A knowledge pack is trained on them.</p>}
      {s.waits && s.learn ? (
        <div className="num mt-1 flex flex-wrap items-center gap-x-3 text-sm">
          <p role="status" className="min-w-0 flex-1 text-pretty">Will be written {l?.v ? "again " : ""}by itself, {choiceText(s.learn, names)}: {s.waits}.</p>
          <Button size="sm" variant="ghost" onClick={() => void run("leave it", () => api.knowledge.act(s.id, "stop"), "Left until the source changes or you start it")}>Not now</Button>
        </div>
      ) : null}
      {s.pack?.job && underWay(s) ? <p role="status" className="mt-1 text-sm text-pretty">{s.pack.job.state === "queued" && s.pack.job.mode === "night" ? "Its pack is in the night queue" : "Its pack is being trained"}: <Link to={`/models/training/${encodeURIComponent(s.pack.job.id)}`} className="underline underline-offset-3">show the training</Link>.</p>
        : s.pack?.job?.why ? <p className="mt-1 text-sm text-pretty text-warn [overflow-wrap:anywhere]">The last training: {s.pack.job.why}. <Link to={`/models/training/${encodeURIComponent(s.pack.job.id)}`} className="underline underline-offset-3">Show it</Link></p> : null}
      {l?.v && !s.writing ? (
        <p className="num mt-1 text-sm text-pretty text-fg-3">
          {count(l.rows ?? 0, "sentence")} to learn from and {count(test, "question")} kept for the test{l.test?.update ? `, ${int(l.test.update)} of them on facts where the model still gives the older value` : ""}, in {(l.languages ?? []).map((x) => names[x] ?? x).join(" and ")}. Written {ago(l.at)}{l.by ? ` by ${byText(l.by)}` : ""}.
          {s.learn?.night ? " Written again when the source changes." : ""}
        </p>
      ) : null}
      {l && !s.writing && chosenText(l) ? <p className="num mt-1 text-sm text-pretty text-fg-3">{chosenText(l)}.{l.unread ? ` ${count(l.unread, "section")} could not be read: write again to try them.` : ""}</p> : null}
      {s.writing ? null : <Names names={s.names} />}
      {s.left?.length && !s.writing ? (
        <details className="num mt-2 text-sm">
          <summary className="cursor-pointer text-fg-3 hover:text-fg">What did not fit, by section</summary>
          <ul className="mt-1.5 list-disc space-y-0.5 pl-5 text-fg-2 [overflow-wrap:anywhere]">
            {s.left.slice(0, LEFT_SHOWN).map((x, i) => <li key={i}>{x.page}{x.section ? `, ${x.section}` : ""}: {count(x.facts, "fact")} <Button size="sm" variant="ghost" onClick={() => void run("pin them", () => api.knowledge.act(s.id, "fact", { sha: x.sha, section: x.n, do: "pin" }), "Pinned: written first next time")}>Pin</Button></li>)}
            {s.left.length > LEFT_SHOWN ? <li>and {count(s.left.length - LEFT_SHOWN, "more section")}</li> : null}
          </ul>
          <p className="mt-1.5 text-pretty text-fg-3">Pin a section to take its facts in first, or raise the number of facts. Both count from the next writing on.</p>
        </details>
      ) : null}
      {l?.cut && !s.writing ? <p className="mt-2 text-sm text-warn [overflow-wrap:anywhere]">{int(l.cut.replies)} {l.cut.replies === 1 ? "reply" : "replies"} could not be used, so facts may be missing. The last one: {l.cut.last}.</p> : null}
      {l?.error && !s.writing ? <p role="alert" className="mt-2 text-sm text-warn [overflow-wrap:anywhere]">The last writing ended early: {l.error}.</p> : null}
      {s.retrain !== undefined && s.learn && s.pack && !s.pack.why ? (
        <div className="mt-3 border-t border-line pt-3">
          <div className="flex items-center justify-between gap-3 text-sm">
            <span aria-hidden="true">Train the pack again when its text changed</span>
            <Switch label="Train the pack again when its text changed" checked={s.retrain} onCheckedChange={(retrain) => void run("change it", () => api.knowledge.act(s.id, "edit", { retrain }))} />
          </div>
          <p className="mt-1 text-sm text-pretty text-fg-3">{s.learn.night ? "In the next night, after the text was written anew. An alias that has the pack on keeps its version until you take the new one." : "Its text is not written again by itself, so nothing starts by itself. Turn that on under Write again."}</p>
        </div>
      ) : null}
      {training ? <TrainDialog source={s} onClose={() => setTraining(false)} send={(night) => run(night ? "queue the training" : "start the training", () => api.knowledge.act(s.id, "train", { night }), night ? "In the night queue" : "The training starts when the engine is idle")} /> : null}
      {open ? <WriteDialog source={s} overview={overview} onClose={() => setOpen(false)} send={(body) => run("start the writing", () => api.knowledge.act(s.id, "write", { ...body }))} /> : null}
    </Panel>
  )
}


const ENDED = ["ready", "done", "stopped", "failed"]          // ready: taken out of the queue
const underWay = (s: SourceDetail) => !!s.pack?.job && !ENDED.includes(s.pack.job.state)

/** Said before a pack is trained: how much, how long, and that nobody is answered meanwhile. */
function TrainDialog({ source: s, onClose, send }: { source: SourceDetail; onClose(): void; send(night: boolean): Promise<boolean> }) {
  const night = s.pack?.night, [busy, setBusy] = useState(false), n = s.learnt?.facts ?? 0, seconds = s.pack?.seconds, weak = s.learnt?.weak
  const says: [string, string][] = [
    ["Facts", `${weak === undefined ? "At most " : ""}${int(n)}, each found by its own name.${weak === undefined ? " This text was written before facts with weak names were left out; that happens now, when it is trained." : weak ? ` ${int(weak)} more are left out because a pack would not find them reliably: see "Weak name" under Facts.` : ""}`],
    ["Time", seconds != null ? `About ${duration(seconds)}, longer when chats interrupt it.` : "Not known yet: this way of training has not been measured here."],
    ["Meanwhile", s.pack?.beside ? "The engine goes on answering. It lends one of the two cards to the training, so answers are slower until it is done." : "The engine is off. A request wakes it, which took 23 to 93 seconds when measured: the training pauses, and goes on once the engine has been idle again."],
    ...(night ? [["Tonight", `Between ${night.start} and ${night.end} (${night.tz}), before the adapters. What is not done by then goes on the next night.${night.enabled ? "" : " The night queue is off at the moment, so nothing starts until you turn it on."}`] as [string, string]] : []),
    ["After it", "The pack is in the library, switched off everywhere, and nothing has tested it. Switch it on for an alias and ask about some of the names."],
  ]
  const start = async (tonight: boolean) => { setBusy(true); if (await send(tonight)) onClose(); else setBusy(false) }
  return (
    <Modal open onOpenChange={(o) => { if (!o) onClose() }} title={`Train a pack from ${s.name}?`}
      footer={<><Button onClick={onClose}>Cancel</Button>{night ? <Button disabled={busy} onClick={() => void start(true)}>Tonight</Button> : null}<Button variant="primary" disabled={busy} onClick={() => void start(false)}>Start training</Button></>}>
      <dl className="grid grid-cols-[auto_minmax(0,1fr)] gap-x-4 gap-y-2.5 text-sm">
        {says.map(([k, v]) => <div key={k} className="contents"><dt className="text-fg-3">{k}</dt><dd className="num min-w-0 text-pretty">{v}</dd></div>)}
      </dl>
    </Modal>
  )
}

function WriteDialog({ source: s, overview, onClose, send }: { source: SourceDetail; overview: Overview; onClose(): void; send(body: Learn): Promise<boolean> }) {
  const names = overview.languages ?? {}, range = overview.facts ?? { min: 10, max: 5000, default: 300 }
  const [picked, setPicked] = useState(s.learn?.languages ?? overview.trained ?? ["en"]), [facts, setFacts] = useState(String(s.learn?.facts ?? range.default)), [night, setNight] = useState(s.learn?.night ?? true), [wordings, setWordings] = useState(String(s.learn?.wordings ?? overview.wordings?.default ?? "")), [subject, setSubject] = useState(s.learn?.subject ?? s.subject), [busy, setBusy] = useState(false)
  const n = Number(facts), wrong = !Number.isInteger(n) || n < range.min || n > range.max, forms = overview.wordings, m = Number(wordings), few = !!forms && (!Number.isInteger(m) || m < forms.min || m > forms.max), path = /[/\\]/.test(subject), ready = !wrong && !few && !path && !!subject.trim() && picked.length > 0 && !busy
  const submit = async () => { setBusy(true); if (await send({ languages: Object.keys(names).filter((k) => picked.includes(k)), facts: n, night, subject: subject.trim(), ...(forms ? { wordings: m } : {}) })) onClose(); else setBusy(false) }
  return (
    <Modal open onOpenChange={(o) => { if (!o) onClose() }} title="Write learning text" description={`Written by ${doneBy(overview.who)}, from the ${things(s)}s. Your requests always go first. What is written already is kept.`}
      footer={<><Button onClick={onClose}>Cancel</Button><Button type="submit" form="write-text" variant="primary" disabled={!ready}>Start writing</Button></>}>
      <form id="write-text" className="flex flex-col gap-4" onSubmit={(e) => { e.preventDefault(); if (ready) void submit() }}>
        {isRows(s) ? null : <Field label="Name of the subject" error={path ? "A name, not a path" : undefined} hint={s.learn && subject.trim() !== s.learn.subject ? "With another name everything is written anew." : "What people call it, such as Next.js. The sentences and questions say this name."}>
          {(c) => <Input {...c} maxLength={60} value={subject} onChange={(e) => setSubject(e.target.value)} />}
        </Field>}
        <Languages legend="Taught in" names={names} picked={picked} onChange={setPicked} hint="English is enough for most: the model thinks in English whatever it is asked in. Each further language takes its own time." />
        <Field label="Facts at most" error={wrong ? `A whole number from ${int(range.min)} to ${int(range.max)}` : undefined} hint={n > range.default ? `More than ${int(range.default)} facts in one pack has not been shown to work.` : "What the model knows already is left out; the rest goes in by worth."}>
          {(c) => <Input {...c} inputMode="numeric" className="w-32" value={facts} onChange={(e) => setFacts(e.target.value.trim())} />}
        </Field>
        {forms ? (
          <Field label="Questions a fact" error={few ? `A whole number from ${forms.min} to ${forms.max}` : undefined} hint="Different ways to ask for it that are trained. Each names what the fact is about.">
            {(c) => <Input {...c} inputMode="numeric" className="w-32" value={wordings} onChange={(e) => setWordings(e.target.value.trim())} />}
          </Field>
        ) : null}
        <label className="flex items-center gap-2"><input type="checkbox" className="size-4 accent-fg" checked={night} onChange={(e) => setNight(e.target.checked)} />Write again when the source changes</label>
      </form>
    </Modal>
  )
}

function Languages({ legend, names, picked, onChange, hint }: { legend: string; names: Record<string, string>; picked: string[]; onChange(v: string[]): void; hint: string }) {
  return (
    <fieldset>
      <legend className="mb-1.5 text-sm font-medium text-fg-2">{legend}</legend>
      <div className="grid grid-cols-2 gap-x-4 gap-y-1.5">
        {Object.entries(names).map(([k, name]) => (
          <label key={k} className="flex items-center gap-2"><input type="checkbox" className="size-4 accent-fg" checked={picked.includes(k)} onChange={(e) => onChange(e.target.checked ? [...picked, k] : picked.filter((x) => x !== k))} />{name}</label>
        ))}
      </div>
      <p className="mt-1.5 text-sm text-pretty text-fg-3">{hint}</p>
    </fieldset>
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
