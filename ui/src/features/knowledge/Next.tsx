/** What is due now on a source's way to its use: what will happen, with which settings, about how long, and the button that does it. */
import { useState } from "react"
import { Link } from "react-router"

import { api } from "@/api/client"
import { Button } from "@/components/ui/button"
import { Meter } from "@/components/ui/meter"
import { Panel } from "@/components/ui/panel"
import { int } from "@/lib/format"
import { useNow } from "@/lib/useNow"
import type { useDo } from "./bits"
import { choiceText, chosenText, count, doneBy, isRows, learntText, nextText, things, type Learn, type Overview, type SourceDetail } from "./domain"
import { byAlias, trainSays, writeTime, type Step } from "./due"
import { WriteDialog } from "./Learning"
import { canLookUp } from "./lookUp"
import type { Pack } from "./packData"

const upper = (text: string) => text[0].toUpperCase() + text.slice(1)

export function Next({ source: s, overview, step, pack, run, busy }: { source: SourceDetail; overview: Overview; step: Step; pack?: [string, Pack]; run: ReturnType<typeof useDo>["run"]; busy: boolean }) {
  const [open, setOpen] = useState(false), names = overview.languages ?? {}, w = s.writing, job = s.pack?.job, l = s.learnt ?? { error: null }
  const learn: Learn = s.learn ?? { languages: overview.trained ?? ["en"], facts: overview.facts?.default ?? 300, night: true, subject: s.subject, ...(overview.wordings ? { wordings: overview.wordings.default } : {}) }
  const write = (body: Learn) => run("start the writing", () => api.knowledge.act(s.id, "write", { ...body }))
  const train = (night: boolean) => void run(night ? "queue the training" : "start the training", () => api.knowledge.act(s.id, "train", { night }), night ? "In the night queue" : "The training starts when the engine is free")
  const again = !!s.learnt?.v, tonight = s.pack?.night, next = nextText(s, useNow(10))
  const shown: { title: string; about?: string; says?: [string, string][]; buttons?: React.ReactNode; more?: React.ReactNode } =
    step === "read" ? { title: "The source is being read", more: <Progress label="Read" done={s.progress?.done ?? 0} total={s.progress?.total ?? 0} />, about: "What comes next is offered as soon as it is here." }
    : step === "empty" ? { title: s.kind === "upload" ? "Add the first file" : "Nothing could be read yet", about: s.kind === "upload" ? canLookUp(s) ? "On the right. Things can be looked up in it soon after." : "On the right. A model picks the facts from it." : `The reason stands on the right. ${upper(next || "check it again when the link is right")}.` }
    : step === "writing" ? {
      title: "The learning text is being written", more: <><p role="status" className="num text-pretty">{upper(learntText(s))}.</p>{w!.total ? <Progress label={w!.step} done={w!.done} total={w!.total} quiet /> : null}</>,
      buttons: <><Button onClick={() => void run("stop it", () => api.knowledge.act(s.id, "stop"))}>Stop writing</Button>{w!.auto ? <Button variant="ghost" onClick={() => setOpen(true)}>Change</Button> : null}</>,
    }
    : step === "write" ? {
      title: !again ? "Write the learning text" : s.learnt!.v !== s.version ? "The source changed: write its learning text again" : "Your blocks changed: write the learning text again",
      about: again && s.learnt!.v === s.version ? "The text below was written without this change, so no pack is trained on it. Facts that the blocks leave as they were are not written again."
        : isRows(s) ? "The rows are the facts. What the model knows already is left out, and a model asks for the rest in other words, unless the dataset does so itself. A knowledge pack is trained on them."
        : `A model picks facts from the ${things(s)}s, each with the words it rests on, and puts them into sentences and questions. A knowledge pack is trained on them.`,
      says: [["With", upper(choiceText(learn, names).replace(/^with /, ""))], ["Done by", doneBy(overview.who)], ["Time", writeTime(s, overview, learn.facts)], ["Meanwhile", "Your requests always go first. What is written stays when it is stopped."],
        ...(s.waits && s.learn ? [["By itself", `Will be written ${again ? "again " : ""}by itself: ${s.waits}.`] as [string, string]] : [])],
      buttons: <><Button variant={canLookUp(s) && !again ? "secondary" : "primary"} disabled={busy || !s.version} onClick={() => { if (learn.subject.trim()) void write(learn); else setOpen(true) }}>{again ? "Write again" : "Write learning text"}</Button><Button disabled={!s.version} onClick={() => setOpen(true)}>Settings</Button>
        {s.waits && s.learn ? <Button variant="ghost" onClick={() => void run("leave it", () => api.knowledge.act(s.id, "stop"), "Left until the source changes or you start it")}>Not now</Button> : null}</>,
    }
    : step === "train" ? {
      title: pack ? "Train the pack again" : "Train a pack", about: pack ? "The learning text is newer than the pack that was made from it." : "The facts below go into a table beside the model, each found by its name.", says: trainSays(s),
      buttons: <><Button variant="primary" disabled={busy} onClick={() => train(false)}>Start training</Button>{tonight ? <Button disabled={busy} onClick={() => train(true)}>Tonight</Button> : null}</>,
    }
    : step === "training" ? { title: job!.state === "queued" && job!.mode === "night" ? "Its pack is in the night queue" : "Its pack is being trained", about: job!.why ? `${upper(job!.why)}.` : "It lands in the library, switched off everywhere.", buttons: <Go to={`/models/training/${encodeURIComponent(job!.id)}`}>Show the training</Go> }
    : step === "use" ? { title: "Switch the pack on for an alias", about: "It is in the library and on for no alias yet. Switch it on, then ask about some of the names below.", buttons: <Go primary to={`/models/knowledge?pack=${encodeURIComponent(pack![0])}`}>Open the pack</Go> }
    : step === "used" ? { title: `In use: ${byAlias(pack![1])}`, about: `Nothing is due. ${s.kind === "upload" ? "Files that you add are read at once." : `The source is ${next || "being read"}.`}`, buttons: <Go to={`/models/knowledge?pack=${encodeURIComponent(pack![0])}`}>Show the pack</Go> }
    : step === "none" ? {
      title: "No fact is left to teach", about: `${l.found ? `${chosenText(l)}. The tabs below show which, and why. Say of one that it holds, or pin it, and write again.` : "The model picked none from these pages."}`,
      buttons: <><Button variant="primary" disabled={busy} onClick={() => void write(learn)}>Write again</Button><Button onClick={() => setOpen(true)}>Settings</Button></>,
    }
    : { title: "The learning text is written", about: s.pack?.why ? `No pack can be trained here: ${s.pack.why}.` : "No pack can be trained on this server." }
  return (
    <Panel title={<span className="text-lg">{shown.title}</span>} note={canLookUp(s) && !["read", "empty", "training"].includes(step) ? "For its pack" : undefined} signal={step} light={step === "writing" || step === "read" ? "var(--read)" : step === "used" ? "var(--ok)" : undefined}>
      <div className="flex flex-col gap-3">
        {shown.about ? <p className="max-w-160 text-pretty text-fg-2">{shown.about}</p> : null}
        {shown.more}
        {shown.says ? <dl className="grid grid-cols-[auto_minmax(0,1fr)] gap-x-4 gap-y-2">{shown.says.map(([k, v]) => <div key={k} className="contents"><dt className="text-fg-3">{k}</dt><dd className="num max-w-160 min-w-0 text-pretty">{v}</dd></div>)}</dl> : null}
        {job?.why && step !== "training" ? <p className="text-pretty text-warn [overflow-wrap:anywhere]">{job.state === "queued" ? "Its training waits" : "The last training"}: {job.why}. <Link to={`/models/training/${encodeURIComponent(job.id)}`} className="underline underline-offset-3">Show it</Link></p> : null}
        {l.error && !w && step !== "none" ? <p role="alert" className="text-pretty text-warn [overflow-wrap:anywhere]">The last writing ended early: {l.error}.</p> : null}
        {shown.buttons ? <div className="mt-1 flex flex-wrap gap-2">{shown.buttons}</div> : null}
      </div>
      {open ? <WriteDialog source={s} overview={overview} onClose={() => setOpen(false)} send={write} /> : null}
    </Panel>
  )
}

const Go = ({ to, primary, children }: { to: string; primary?: boolean; children: React.ReactNode }) => (
  <Link to={to} className={primary ? "inline-flex h-9 items-center rounded-md bg-solid px-3.5 font-medium text-on-solid hover:opacity-90" : "inline-flex h-9 items-center rounded-md border border-line-strong px-3.5 font-medium hover:bg-hover"}>{children}</Link>
)

function Progress({ label, done, total, quiet }: { label: string; done: number; total: number; quiet?: boolean }) {
  return (
    <div>
      {quiet || !total ? null : <p role="status" className="num mb-1.5">{label} {int(done)} of {int(total)}</p>}
      <Meter live total={total || 1} label={`${label}: ${int(done)} of ${int(total)}`} parts={[{ label, value: done, className: "bg-read" }]} />
    </div>
  )
}

/** The first facts of a dataset, as they stand in it. */
export function Samples({ source: s, showAll }: { source: SourceDetail; showAll(): void }) {
  if (!s.sample?.length) return null
  return (
    <Panel title="Facts in the dataset" note={`The first ${s.sample.length} of ${count(s.pages, "row")}`} actions={<Button size="sm" onClick={showAll}>Show all</Button>}>
      <ul aria-label="Facts in the dataset" className="divide-y divide-line">
        {s.sample.map((f, n) => (
          <li key={n} className="grid gap-x-4 py-2 sm:grid-cols-[minmax(0,1fr)_minmax(0,14rem)]">
            <p className="min-w-0 text-pretty [overflow-wrap:anywhere]">{f.question}<span className="block text-sm text-fg-3">Woken by {f.subject}</span></p>
            <p className="min-w-0 font-medium [overflow-wrap:anywhere]">{f.answer}</p>
          </li>
        ))}
      </ul>
    </Panel>
  )
}
