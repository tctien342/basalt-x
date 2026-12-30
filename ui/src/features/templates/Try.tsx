/** The same question to the original and to this template, also as it stands on screen: both replies and what they cost. */
import { useState } from "react"
import { IconPlayerPlayFilled, IconPlayerStopFilled } from "@tabler/icons-react"
import { cn } from "cn"

import { api } from "@/api/client"
import { Badge, Status } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Field, Input, Textarea } from "@/components/ui/fields"
import { ErrorNote } from "@/components/ui/panel"
import { Segmented } from "@/components/ui/segmented"
import { Select } from "@/components/ui/select"
import { Markdown } from "@/features/models/bits"
import { isOver, thinkingSoFar } from "@/features/thinking/stream"
import { duration, fixed, int } from "@/lib/format"
import { usePoll } from "@/lib/usePoll"
import { asRequest, type Words } from "./domain"
import { useSamples } from "./feed"
import { callsRead, questionsOf, startRun, stopRun, useRun, type Answered, type Order, type Run } from "./runs"

/** Kept while one goes from template to template. */
let asked = { questions: "Why is the sky blue? Answer in two sentences.", model: "", effort: "", tools: "", temperature: "0" }

export function Try({ name, mine, usedBy, blocked, words }: { name: string; mine: Order["mine"]; usedBy: string[]; blocked: string; words?: Words }) {
  const [form, setForm] = useState(asked), set = (to: Partial<typeof asked>) => setForm((a) => (asked = { ...a, ...to })), run = useRun(), busy = !!run && !run.over
  const models = usePoll("thinking-models", async () => (await api.models()).data ?? [], { intervalMs: 60_000 }).data, samples = useSamples().data?.filter((s) => s.request.tools?.length) ?? []
  const model = models?.find((m) => m.id === form.model) ?? models?.find((m) => usedBy.includes(m.id)) ?? models?.[0], efforts = model?.reasoning?.supported_efforts ?? [], effort = efforts.includes(form.effort) ? form.effort : "", questions = questionsOf(form.questions), heat = Number(form.temperature), badHeat = !form.temperature.trim() || !(heat >= 0 && heat <= 2)
  const start = () => { if (model && !busy && !blocked && questions.length && !badHeat) void startRun({ name, mine, questions, model: model.id, temperature: heat, settings: asRequest(effort === "none" ? { thinking: false } : { thinking: true, effort }), tools: samples.find((s) => s.id === form.tools)?.request.tools }) }
  return (
    <div className="@container flex flex-col gap-4">
      <form className="flex flex-col gap-3" onSubmit={(e) => { e.preventDefault(); start() }}>
        <Field label="Questions" hint={questions.length > 1 ? `${questions.length} questions, asked one after another.` : "A line with --- begins the next question."}>{(c) => <Textarea {...c} rows={3} className="field-sizing-content max-h-56 min-h-20" value={form.questions} onChange={(e) => set({ questions: e.target.value })} onKeyDown={(e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); start() } }} />}</Field>
        <div className="grid grid-cols-2 gap-3">
          <Field label="Model or alias">{(c) => <Select {...c} className="w-full" disabled={!models?.length} placeholder={models ? "None is there" : "Loading…"} value={model?.id ?? ""} onChange={(id) => set({ model: id })} options={(models ?? []).map((m) => ({ value: m.id, title: m.id }))} />}</Field>
          <Field label="Effort">{(c) => <Select {...c} className="w-full" value={effort} onChange={(e) => set({ effort: e })} options={[{ value: "", title: "As usual" }, ...efforts.map((e) => ({ value: e, title: e === "none" ? "Without thinking" : e }))]} />}</Field>
          <Field label="Tools">{(c) => <Select {...c} className="w-full" value={samples.some((s) => s.id === form.tools) ? form.tools : ""} onChange={(tools) => set({ tools })} options={[{ value: "", title: "None" }, ...samples.map((s) => ({ value: s.id, title: `Of the sample “${s.title}”`, about: "The model may call them. A call is shown and never run." }))]} />}</Field>
          <Field label="Temperature" error={badHeat ? "A number from 0 to 2." : undefined}>{(c) => <Input {...c} inputMode="decimal" autoComplete="off" className="num" value={form.temperature} onChange={(e) => set({ temperature: e.target.value.replace(",", ".") })} />}</Field>
        </div>
        <div className="flex flex-wrap items-center gap-3">
          {busy ? <Button onClick={stopRun}><IconPlayerStopFilled />Stop</Button> : <Button type="submit" disabled={!model || !!blocked || !questions.length || badHeat}><IconPlayerPlayFilled />Ask both</Button>}
          <p className={cn("min-w-0 flex-1 text-sm text-pretty", blocked ? "text-warn" : "text-fg-3")}>{blocked || `The same seed for both, one after the other. ${"source" in mine ? "The text on screen is used as it is." : ""} Nothing is saved, not in your chats and not in the notes.`}</p>
        </div>
      </form>
      {run ? <Result key={run.id} run={run} marker={words?.markers.find((m) => /^<[^/].*call/.test(m.name))?.name} /> : null}
    </div>
  )
}

const READ = { none: "None", read: "Read", lost: "Written, not read" } as const
function Result({ run, marker }: { run: Run; marker?: string }) {
  const [picked, setPicked] = useState<number | null>(null), writing = run.rounds.findIndex((r) => !isOver(r.original) || !isOver(r.mine)), n = Math.min(picked ?? (writing < 0 ? run.rounds.length - 1 : writing), run.rounds.length - 1), now = run.rounds[n]
  const done = run.rounds.filter((r) => r.original.state === "done" && r.mine.state === "done")
  const mean = (of: (r: Answered) => number | null, side: "original" | "mine") => { const list = done.flatMap((r) => of(r[side]) ?? []); return list.length ? list.reduce((a, b) => a + b, 0) / list.length : null }
  const rows: [string, (r: Answered) => number | null, (v: number) => string][] = [["Tokens of the prompt", (r) => r.prompt, int], ["Tokens of thinking", (r) => thinkingSoFar(r).tokens, int], ["Tokens of the answer", (r) => r.answerTokens, int], ["Tokens a second", (r) => r.speed, (v) => fixed(v)], ["Time", (r) => r.took, duration]]
  const lost = (side: "original" | "mine") => { const all = done.map((r) => callsRead(r[side], marker)); return all.includes("lost") ? "lost" : all.includes("read") ? "read" : "none" }
  return (
    <section aria-label="Compared" className="flex flex-col gap-4 border-t border-line pt-4">
      <table className="num w-full text-left">
        <caption className="mb-1 text-left text-sm text-fg-3">{!done.length ? "Waiting for both replies" : run.rounds.length > 1 ? `Means of ${done.length} of ${run.rounds.length} questions` : "One question says little: take several before you judge."}</caption>
        <thead><tr className="text-sm text-fg-3"><th className="font-normal"><span className="sr-only">What</span></th><th className="pr-3 pb-1 align-bottom font-normal">Original</th><th className="pb-1 font-normal [overflow-wrap:anywhere]">{run.name}</th></tr></thead>
        <tbody className="divide-y divide-line border-t border-line">
          {rows.map(([label, of, text]) => <tr key={label}><th scope="row" className="py-1 pr-3 font-normal text-fg-2">{label}</th>{(["original", "mine"] as const).map((side) => { const v = mean(of, side); return <td key={side} className="py-1 pr-3">{v === null ? "–" : text(v)}</td> })}</tr>)}
          <tr><th scope="row" className="py-1 pr-3 font-normal text-fg-2">Tool calls</th>{(["original", "mine"] as const).map((side) => <td key={side} className={cn("py-1 pr-3", done.length && lost(side) === "lost" && "text-err")}>{done.length ? READ[lost(side)] : "–"}</td>)}</tr>
        </tbody>
      </table>
      {run.rounds.length > 1 ? <Segmented label="Which question" value={String(n)} onChange={(v) => setPicked(Number(v))} options={run.rounds.map((_, i) => ({ value: String(i), label: String(i + 1) }))} /> : null}
      {run.rounds.length > 1 ? <p className="text-sm text-fg-2 [overflow-wrap:anywhere]">{now.question}</p> : null}
      <div className="grid gap-4 @lg:grid-cols-2">
        <ReplyView key={`o${n}`} title="Original" r={now.original} over={run.over} marker={marker} />
        <ReplyView key={`m${n}`} title={run.name} r={now.mine} over={run.over} marker={marker} />
      </div>
    </section>
  )
}
const WORD: Record<Answered["state"], [string, "neutral" | "ember" | "read" | "ok" | "err"]> = { waiting: ["Waiting", "neutral"], thinking: ["Thinking", "ember"], answering: ["Answering", "ember"], done: ["Finished", "ok"], stopped: ["Stopped", "neutral"], failed: ["Failed", "err"] }
function ReplyView({ title, r, over, marker }: { title: string; r: Answered; over: boolean; marker?: string }) {
  const [word, tone] = r.state === "waiting" && over ? (["Not asked", "neutral"] as const) : WORD[r.state], t = thinkingSoFar(r), calls = callsRead(r, marker)
  return (
    <article aria-label={title} className="min-w-0 border-l-2 border-line-strong pl-3">
      <header className="flex flex-wrap items-baseline justify-between gap-2"><h3 className="font-medium [overflow-wrap:anywhere]">{title}</h3><Status tone={tone} live={!over && !isOver(r) && r.state !== "waiting"} className="text-sm">{word}</Status></header>
      {r.thinking ? <details className="mt-1 text-sm"><summary className="min-h-7 rounded-sm py-1 text-fg-3 hover:text-fg">Thinking, {t.about ? "~" : ""}{int(t.tokens)} tokens</summary><p className="max-h-72 overflow-y-auto whitespace-pre-wrap text-fg-2 [overflow-wrap:anywhere]">{r.thinking}</p></details> : null}
      {r.answer ? <Markdown text={r.answer} className="mt-1" /> : null}
      {r.calls.map((c, i) => <div key={i} className="mt-2 text-sm"><p className="flex items-center gap-2"><Badge tone={calls === "lost" ? "err" : "ok"}>{READ[calls]}</Badge><code className="font-mono [overflow-wrap:anywhere]">{c.name}</code></p><pre className="mt-1 font-mono whitespace-pre-wrap text-fg-2 [overflow-wrap:anywhere]">{c.arguments}</pre></div>)}
      {r.state === "failed" ? <div className="mt-2"><ErrorNote>{r.error}</ErrorNote></div> : null}
    </article>
  )
}
