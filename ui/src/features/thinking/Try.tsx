/** The same question without a template and with the draft on screen: both replies as they come, and what the difference is. */
import { memo, useEffect, useLayoutEffect, useRef, useState, type CSSProperties, type ReactNode } from "react"
import { IconPlayerPauseFilled, IconPlayerPlayFilled, IconPlayerStopFilled } from "@tabler/icons-react"
import { cn } from "cn"

import { api } from "@/api/client"
import { Status } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Field, Textarea } from "@/components/ui/fields"
import { Empty, ErrorNote, Panel } from "@/components/ui/panel"
import { Segmented } from "@/components/ui/segmented"
import { Select } from "@/components/ui/select"
import { Sideways } from "@/components/ui/sideways"
import { Markdown } from "@/features/models/bits"
import { clock, duration, int } from "@/lib/format"
import { useMediaQuery } from "@/lib/useMediaQuery"
import { usePoll } from "@/lib/usePoll"
import { LengthBar, PhaseUse } from "./Bar"
import { budget, change, draftOf, median, phaseColor, sameDraft, templateOf, times, type Draft, type Template } from "./domain"
import { Inserted, OwnWords } from "./Preview"
import { clearRuns, startRun, stopRun, useRunList, type Run } from "./runs"
import { SAMPLES } from "./samples"
import { answerSoFar, defersOf, insertsOf, isOver, phaseCounts, phaseNow, pieces, thinkingSoFar, type Piece, type Reply, type Why } from "./stream"

const cap = (s: string) => s.charAt(0).toUpperCase() + s.slice(1)
/** Kept while one goes from template to template. */
let asked = { question: SAMPLES[0].text, model: "", effort: "", times: "1" }

export function Try({ draft, usedBy, blocked, setTarget, setDraft }: { draft: Draft; /** Aliases that think by it: the first is asked, unless another was chosen. */ usedBy: string[]; blocked: string; setTarget(v: number): void; setDraft(d: Draft): void }) {
  const [ask, setAsk] = useState(asked), set = (to: Partial<typeof asked>) => setAsk((a) => (asked = { ...a, ...to }))
  const models = usePoll("thinking-models", async () => (await api.models()).data ?? [], { intervalMs: 60_000 }).data
  const runs = useRunList(), [picked, setPicked] = useState<number | null>(null), run = runs.find((r) => r.id === picked) ?? runs[0], busy = runs.some((r) => !r.over)
  useEffect(() => stopRun, [])          // leaving ends the replies on the server
  const model = models?.find((m) => m.id === ask.model) ?? models?.find((m) => usedBy.includes(m.id)) ?? models?.[0], efforts = (model?.reasoning?.supported_efforts ?? []).filter((e) => e !== "none"), usual = model?.reasoning?.default_effort
  const effort = efforts.includes(ask.effort) ? ask.effort : "", sample = SAMPLES.find((s) => s.text === ask.question)
  const start = () => { if (!model || busy || blocked || !ask.question.trim()) return; setPicked(null); void startRun({ question: ask.question.trim(), model: model.id, effort, template: templateOf(draft), times: Number(ask.times) }); requestAnimationFrame(() => document.getElementById("compared")?.scrollIntoView({ block: "nearest" })) }
  return (
    <section id="try" aria-label="Try it" className="mt-6 flex scroll-mt-4 flex-col gap-4">
      <div className={cn("grid items-start gap-4", runs.length && "lg:grid-cols-[minmax(0,1fr)_20rem] xl:grid-cols-[minmax(0,1fr)_24rem]")}>
        <Panel title="Try it" note="The same question, without a template and with the one on screen">
          <form onSubmit={(e) => { e.preventDefault(); start() }}>
            <div className="mb-2 flex items-center gap-2">
              <span className="shrink-0 text-sm text-fg-3">Begin with</span>
              <Sideways at={sample?.id} className="flex-1" row="gap-1.5">{SAMPLES.map((s) => <Button key={s.id} size="sm" variant={s === sample ? "secondary" : "ghost"} aria-pressed={s === sample} onClick={() => set({ question: s.text })}>{s.name}</Button>)}</Sideways>
            </div>
            <Textarea aria-label="Question" rows={4} className="field-sizing-content max-h-64 min-h-24" placeholder="A question of your own, best one from your daily work" value={ask.question} onChange={(e) => set({ question: e.target.value })}
              onKeyDown={(e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); start() } }} />
            <div className="mt-3 flex flex-wrap items-end gap-x-4 gap-y-3">
              <Field label="Model or alias" className="flex-[2_1_14rem]">{(c) => <Select {...c} className="w-full" disabled={!models?.length} placeholder={models ? "None is there" : "Loading…"} value={model?.id ?? ""} onChange={(id) => set({ model: id })} options={(models ?? []).map((m) => ({ value: m.id, title: m.id }))} />}</Field>
              <Field label="Effort" className="flex-[1_1_9rem]">{(c) => <Select {...c} className="w-full" value={effort} onChange={(e) => set({ effort: e })} options={[{ value: "", title: usual ? `As usual (${usual})` : "As usual" }, ...efforts.map((e) => ({ value: e, title: cap(e) }))]} />}</Field>
              <div className="flex flex-col gap-1.5"><span id="times" className="text-sm font-medium text-fg-2">Runs a side</span><Segmented label="Runs a side" value={ask.times} onChange={(times) => set({ times })} options={["1", "2", "3", "4", "5"].map((value) => ({ value, label: value }))} className="[&_button]:h-8 [&_button]:px-3" /></div>
              {busy ? <Button onClick={stopRun}><IconPlayerStopFilled />Stop</Button> : <Button type="submit" disabled={!model || !!blocked || !ask.question.trim()}><IconPlayerPlayFilled />Run both</Button>}
            </div>
            <p className={cn("mt-3 text-sm text-pretty", blocked ? "text-warn" : "text-fg-3")}>{blocked || (ask.times === "1" ? "One run says little: the same question is thought about for longer or shorter each time. Take several before you judge." : `${Number(ask.times) * 2} replies, one after another. The medians count.`)}</p>
          </form>
        </Panel>
        {runs.length ? <History runs={runs} shown={run.id} pick={setPicked} /> : null}
      </div>
      {run ? <Result key={run.id} run={run} draft={draft} setTarget={setTarget} setDraft={setDraft} /> : null}
    </section>
  )
}

const thoughts = (r: Reply) => (isOver(r) && r.state === "done" ? thinkingSoFar(r).tokens : null)
const answers = (r: Reply) => (r.state === "done" ? answerSoFar(r).tokens : null)
const pair = (run: Run, of: (r: Reply) => number | null) => ({ plain: median(run.rounds.map((x) => of(x.plain))), led: median(run.rounds.map((x) => of(x.led))) })

function History({ runs, shown, pick }: { runs: Run[]; shown: number; pick(id: number): void }) {
  return (
    <Panel title="Runs of this session" actions={<Button size="sm" variant="ghost" onClick={clearRuns}>Clear</Button>} bodyClassName="px-2 pb-2">
      <ul className="max-h-80 overflow-y-auto">
        {runs.map((r) => {
          const t = pair(r, thoughts), ended = r.rounds.filter((x) => x.led.state === "done").length
          return (
            <li key={r.id}><button type="button" aria-current={r.id === shown ? "true" : undefined} onClick={() => pick(r.id)} className={cn("w-full rounded-md px-2 py-2 text-left transition-colors", r.id === shown ? "bg-raised" : "hover:bg-hover")}>
              <span className="flex items-baseline justify-between gap-3"><span className="min-w-0 truncate font-medium">{r.question}</span><span className="num shrink-0 text-sm text-fg-3">{clock(r.at).slice(0, 5)}</span></span>
              <span className="num block text-sm text-fg-3">{r.template.title || "Draft"}, {int(r.template.target_tokens)}{r.rounds.length > 1 ? `, ${r.rounds.length} runs` : ""}{!r.over ? <span className="text-ember">, running</span> : t.plain !== null && t.led !== null ? <>: thinking <span className="text-fg-2">{change(t.plain, t.led)}</span></> : ended ? "" : ", not finished"}</span>
            </button></li>
          )
        })}
      </ul>
    </Panel>
  )
}

function Result({ run, draft, setTarget, setDraft }: { run: Run; draft: Draft; setTarget(v: number): void; setDraft(d: Draft): void }) {
  const [picked, setPicked] = useState<number | null>(null), [side, setSide] = useState<"plain" | "led">("led"), wide = useMediaQuery("(min-width: 60rem)")
  // while it runs, the one that is being written
  const writing = run.rounds.findIndex((x) => !isOver(x.plain) || !isOver(x.led)), n = Math.min(picked ?? (writing < 0 ? run.rounds.length - 1 : writing), run.rounds.length - 1), now = run.rounds[n]
  const other = !sameDraft({ ...draftOf(run.template), name: "", title: "", about: "" }, { ...draft, name: "", title: "", about: "" })
  return (
    <>
      <div id="compared" className="scroll-my-4">{run.over && !run.rounds.some((x) => x.plain.thinking || x.led.thinking || x.plain.answer || x.led.answer) ? null : <Compare run={run} other={other} target={draft.target} setTarget={setTarget} putBack={() => setDraft(draftOf(run.template))} />}</div>
      {run.rounds.length > 1 || !wide ? (
        <div className="flex flex-wrap items-center gap-3">
          {run.rounds.length > 1 ? <Segmented label="Which run" value={String(n)} onChange={(v) => setPicked(Number(v))} options={run.rounds.map((_, i) => ({ value: String(i), label: `Run ${i + 1}` }))} /> : null}
          {wide ? null : <Segmented label="Which reply" value={side} onChange={(v) => setSide(v as "plain" | "led")} options={[{ value: "plain", label: "Without" }, { value: "led", label: "With the template" }]} />}
        </div>
      ) : null}
      <div className="grid items-start gap-4 min-[60rem]:grid-cols-2">
        {wide || side === "plain" ? <ReplyView key={`plain ${n}`} title="Without a template" reply={now.plain} /> : null}
        {wide || side === "led" ? <ReplyView key={`led ${n}`} title="With the template" reply={now.led} template={run.template} /> : null}
      </div>
    </>
  )
}

/* ---------- the figures ---------- */

function Compare({ run, other, target, setTarget, putBack }: { run: Run; other: boolean; target: number; setTarget(v: number): void; putBack(): void }) {
  const many = run.rounds.length > 1, last = run.rounds[0]
  const of = (f: (r: Reply) => number | null) => { const list = (k: "plain" | "led") => run.rounds.flatMap((x) => f(x[k]) ?? []); return { ...pair(run, f), all: { plain: list("plain"), led: list("led") } } }
  const think = of(thoughts), answer = of(answers), time = of((r) => (r.state === "done" ? r.took : null)), puts = of((r) => (r.state === "done" ? insertsOf(r) : null)), offs = of((r) => (r.state === "done" ? defersOf(r) : null))
  // the bars go along while a single run is written
  const live = (r: Reply) => ({ think: thinkingSoFar(r).tokens, answer: answerSoFar(r).tokens })
  const shown = many ? { plain: { think: think.plain ?? 0, answer: answer.plain ?? 0 }, led: { think: think.led ?? 0, answer: answer.led ?? 0 } } : { plain: live(last.plain), led: live(last.led) }
  const most = Math.max(1, ...Object.values(shown).map((s) => s.think + s.answer)), phases = run.template.phases
  const used = phases.map((_, i) => (many ? median(run.rounds.map((x) => (x.led.state === "done" ? phaseCounts(x.led, phases.length)[i].tokens : null))) ?? 0 : phaseCounts(last.led, phases.length)[i].tokens)), sum = used.reduce((a, b) => a + b, 0) || 1
  const rows: { name: string; got: typeof think; text(v: number): string }[] = [{ name: "Thinking tokens", got: think, text: int }, { name: "Answer tokens", got: answer, text: int }, { name: "Time", got: time, text: duration }]
  const ready = think.plain !== null && think.led !== null, aim = think.plain ? Math.round((think.plain * 0.8) / 10) * 10 : 0
  const spill = ready && think.led! < think.plain! && !!answer.plain && answer.led! > answer.plain * 1.1
  const spread = (list: number[], text: (v: number) => string) => (many && Math.max(...list) > Math.min(...list) ? `${text(Math.min(...list))} to ${text(Math.max(...list))}` : "")
  return (
    <Panel title="Compared" note={many ? `Medians of ${Math.min(think.all.plain.length, think.all.led.length)} of ${run.rounds.length} runs a side` : run.over ? "One run, so take it as a hint" : undefined} signal={run.over && ready ? run.id : undefined}
      actions={other ? <Button size="sm" title="This run used another draft than the one on screen" onClick={putBack}>Put its template back</Button> : undefined}>
      <div className="grid gap-x-8 gap-y-5 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.15fr)]">
        <div className="flex flex-col gap-3 self-center">
          {(["plain", "led"] as const).map((k) => (
            <div key={k}>
              <p className="mb-1 flex justify-between gap-3 text-sm"><span className="text-fg-2">{k === "plain" ? "Without" : "With the template"}</span><span className="num text-fg-3">{int(shown[k].think + shown[k].answer)} tokens</span></p>
              <LengthBar label={`${int(shown[k].think)} tokens of thinking, ${int(shown[k].answer)} of answer`} most={most} parts={[
                ...(k === "plain" ? [{ key: "t", value: shown.plain.think, color: "var(--fg-3)" }] : used.map((u, i) => ({ key: `t${i}`, value: (shown.led.think * u) / sum, color: phaseColor(i) }))),
                { key: "a", value: shown[k].answer, color: "var(--line-strong)" }]} />
            </div>
          ))}
          <p className="text-sm text-fg-3"><i aria-hidden="true" className="mr-1.5 inline-block size-2 rounded-xs bg-line-strong" />The last part is the answer.</p>
        </div>
        <table className="num w-full text-left">
          <thead><tr className="text-sm text-fg-3"><th className="font-normal"><span className="sr-only">What</span></th><th className="pb-1 font-normal">Without</th><th className="pb-1 font-normal">With</th><th className="pb-1 text-right font-normal">Change</th></tr></thead>
          <tbody className="divide-y divide-line border-t border-line">
            {rows.map((r) => (
              <tr key={r.name}><th scope="row" className="py-1.5 pr-3 align-top font-normal text-fg-2">{r.name}</th>
                {(["plain", "led"] as const).map((k) => <td key={k} className="py-1.5 pr-3 align-top">{r.got[k] === null ? "–" : r.text(r.got[k]!)}<span className="block text-sm text-fg-3">{spread(r.got.all[k], r.text)}</span></td>)}
                <td className="py-1.5 text-right align-top font-medium">{change(r.got.plain, r.got.led) || "–"}</td></tr>
            ))}
            <tr><th scope="row" className="py-1.5 pr-3 font-normal text-fg-2">Headings put in</th><td className="py-1.5 text-fg-3">none</td><td className="py-1.5" colSpan={2}>{puts.led === null ? "–" : `${int(puts.led)}${offs.led ? `, put off ${times(offs.led)}` : ""}`}</td></tr>
          </tbody>
        </table>
      </div>
      {ready ? (
        <div className="mt-4 flex flex-col gap-1.5 border-t border-line pt-3 text-sm text-pretty text-fg-3">
          {spill ? <p className="text-warn">The answer grew while the thinking shrank: the model may be thinking in its answer, and that saves nothing.</p> : null}
          {many ? null : <p>Both ran at once, so each took longer than alone. Several runs take turns.</p>}
          {aim >= 50 && aim !== target ? <p className="flex flex-wrap items-center gap-x-3 gap-y-1">A good first aim is 0.8 of what it thinks by itself, here {int(aim)} tokens.<Button size="sm" onClick={() => setTarget(aim)}>Aim for {int(aim)}</Button></p> : null}
        </div>
      ) : null}
    </Panel>
  )
}

/* ---------- one reply ---------- */

const WORD: Record<Reply["state"], { word: string; tone: "neutral" | "ember" | "read" | "ok" | "err"; live?: boolean }> = {
  waiting: { word: "Waiting", tone: "read", live: true }, thinking: { word: "Thinking", tone: "ember", live: true }, answering: { word: "Answering", tone: "ember", live: true }, done: { word: "Finished", tone: "ok" }, stopped: { word: "Stopped", tone: "neutral" }, failed: { word: "Failed", tone: "err" },
}

function ReplyView({ title, reply: r, template }: { title: string; reply: Reply; template?: Template }) {
  const state = WORD[r.state], t = thinkingSoFar(r), counts = template ? phaseCounts(r, template.phases.length) : [], thinks = r.state === "thinking"
  return (
    <Panel title={title} actions={<Status tone={state.tone} live={state.live} className="text-sm">{state.word}</Status>}>
      {template && (r.thinking || !isOver(r)) ? <PhaseUse over={isOver(r)} now={thinks ? phaseNow(r) : -1} phases={template.phases.map((p, i) => ({ text: p.text, budget: budget(template.target_tokens, p.share), used: counts[i] }))} /> : null}
      <Part title="Thinking" note={r.thinking ? `${t.about ? "~" : ""}${int(t.tokens)} tokens` : ""}>
        {r.thinking ? <Thinking reply={r} first={template?.phases[0]?.text} /> : <p className="text-sm text-fg-3">{isOver(r) ? "None." : "Waiting for the first words…"}</p>}
      </Part>
      {r.answer ? <Part title="Answer" note={r.answerTokens !== null ? `${int(r.answerTokens)} tokens` : ""}><Markdown text={r.answer} /></Part> : null}
      {thinks || r.state === "answering" ? <Quiet key={r.thinking.length + r.answer.length} /> : null}
      {r.state === "failed" ? <div className="mt-3"><ErrorNote>{r.error}</ErrorNote></div> : r.state === "stopped" ? <p className="mt-3 text-sm text-fg-3">Stopped after {duration(r.took)}, so it is not in the figures.</p> : null}
      {r.state === "done" && !r.answer ? <Empty className="py-4" title="No answer">It stopped after the thinking.</Empty> : null}
    </Panel>
  )
}

const Part = ({ title, note, children }: { title: string; note: string; children: ReactNode }) => <div className="not-first:mt-3 not-first:border-t not-first:border-line not-first:pt-3"><h3 className="mb-2 flex items-baseline gap-2 font-medium">{title}<span className="num text-sm font-normal text-fg-3">{note}</span></h3>{children}</div>

/** No text for a while (the key is its length, so each new piece starts it again): the server keeps a private tool call to itself while the model writes it, up to a minute for long code. */
function Quiet() {
  const [s, setS] = useState(0)
  useEffect(() => { const began = performance.now(), t = setInterval(() => setS(Math.floor((performance.now() - began) / 1000)), 500); return () => clearInterval(t) }, [])
  return s < 2 ? null : <p className="num mt-3 text-sm text-fg-3">Still writing, most likely a tool call: no text for {s} s</p>
}

/** It follows the writing, unless one scrolled up to read. `first`: the name of a template's first phase, which the model begins by itself. */
function Thinking({ reply: r, first }: { reply: Reply; first?: string }) {
  const box = useRef<HTMLDivElement>(null), stick = useRef(true), live = !isOver(r)
  useLayoutEffect(() => { if (live && stick.current && box.current) box.current.scrollTop = box.current.scrollHeight })
  return (
    <div ref={box} tabIndex={0} role="region" aria-label="Thinking" onScroll={(e) => { const b = e.currentTarget; stick.current = b.scrollHeight - b.scrollTop - b.clientHeight < 40 }} className="max-h-112 overflow-y-auto pr-2 text-fg-2">
      {first !== undefined ? group(pieces(r.thinking, r.marks)).map((g, i) => (
        <div key={i} style={{ "--c": phaseColor(g.phase) } as CSSProperties} className="border-l-2 border-(--c) pb-3 pl-3 last:pb-0">{i ? null : <OwnWords name={first} />}{g.list.map((p, n) => <PieceView key={n} kind={p.kind} text={p.text} why={p.why} />)}</div>
      )) : <p className="border-l-2 border-line-strong pl-3 whitespace-pre-wrap [overflow-wrap:anywhere]">{r.thinking}</p>}
      {r.state === "thinking" ? <i aria-hidden="true" className="pulse-dot mt-1 ml-3.5 block h-3.5 w-1.5 rounded-xs bg-ember" /> : null}
    </div>
  )
}

function group(list: Piece[]): { phase: number; list: Piece[] }[] {
  const out: { phase: number; list: Piece[] }[] = []
  for (const p of list) if (out.at(-1)?.phase === p.phase) out.at(-1)!.list.push(p); else out.push({ phase: p.phase, list: [p] })
  return out
}
const WHY: Record<Why, string> = { question: "it was asking itself something", hedge: "it was having second thoughts", list: "it was in the middle of a list" }
const PieceView = memo(function PieceView({ kind, text, why }: Pick<Piece, "kind" | "text" | "why">) {
  if (kind === "inserted") return <Inserted text={text} />
  if (kind === "closing") return <div className="my-2"><Inserted text={text} note="put in at the limit" /></div>
  if (kind === "defer") return <p className="my-1.5 flex items-center gap-1.5 text-sm text-fg-3"><IconPlayerPauseFilled aria-hidden="true" className="size-3.5 shrink-0" />Next heading put off: {why ? WHY[why] ?? why : "not a good moment"}</p>
  return text.trim() ? <p className="py-1 whitespace-pre-wrap [overflow-wrap:anywhere]">{text.trim()}</p> : null
})
