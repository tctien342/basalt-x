import { memo, useLayoutEffect, useMemo, useRef, useState, type ReactNode } from "react"
import { Link } from "react-router"
import { IconArrowDown, IconBulb, IconChevronRight, IconCopy, IconGauge } from "@tabler/icons-react"
import { cn } from "cn"

import type { MetricsRequest, SlotRow } from "@/api/types"
import { Swap } from "@/components/motion"
import { Badge, Status } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Meter } from "@/components/ui/meter"
import { Empty, ErrorNote } from "@/components/ui/panel"
import { Segmented } from "@/components/ui/segmented"
import { LookedUpList, useLookedUp } from "@/features/knowledge/LookedUp"
import { PhaseUse } from "@/features/thinking/Bar"
import { ledName, times, whyNone, type Led } from "@/features/thinking/domain"
import { ranFacts, ranShort, type RanIn } from "@/features/thinking/modes"
import { Odds } from "@/features/thinking/Odds"
import { aliasName, duration, fixed, int, isNum, NONE, percent } from "@/lib/format"
import { useMediaQuery } from "@/lib/useMediaQuery"
import { useNow } from "@/lib/useNow"
import { Journey } from "./Journey"
import { OwnCalls } from "./OwnCalls"
import { pieces } from "./trace"
import { conversation, copyable, counts, decision, fenced, isLive, kindOf, KINDS, ledOf, leftOut, ran, ranInOf, lossyMode, pretty, rowState, took, when, type Rec, type Seen, type Turn, type View } from "./model"

const VIEWS: View[] = ["conversation", "tools", "request", "response"]

export function Reader({ d, base, slot, seen, ended, view, onView, onCopy }: { d: Rec; base?: string | null; slot?: SlotRow; seen?: Seen; ended?: MetricsRequest; view: View; onView(v: View): void; onCopy(): void }) {
  const state = rowState(d, slot, ended), tools = d.tools?.length ?? 0
  const { what, text } = copyable(d, view)
  // a phone has no room for the actions in the bar that stays: they scroll with the text there
  const roomy = useMediaQuery("(min-width: 40rem)"), raw = roomy ? "Raw " : ""
  const jump = view === "conversation" && !!(d.output || d.reasoning || d.tool_calls?.length), copy = view !== "tools" && !!text
  const actions = jump || copy ? (
    <div className="ml-auto flex gap-1.5">
      {jump ? <Button size="sm" variant="ghost" onClick={() => document.getElementById("latest")?.scrollIntoView({ block: "start" })}><IconArrowDown />Jump to answer</Button> : null}
      {copy ? <Button size="sm" variant="ghost" onClick={onCopy}><IconCopy />Copy {what}</Button> : null}
    </div>
  ) : null
  // with room for it the summary stays, and only the text below it scrolls
  const tall = useMediaQuery("(min-width: 48rem) and (min-height: 45rem)"), summary = <Summary d={d} base={base} slot={slot} seen={seen} ended={ended} state={state} />
  return (
    <article aria-label="Request" className="arrive flex min-h-0 flex-1 flex-col">
      {tall ? summary : null}
      <Follow live={isLive(d)}>
        {tall ? null : summary}
        <div className="sticky top-0 z-10 flex flex-wrap items-center gap-2 border-y border-line bg-surface px-2 py-2 sm:px-4">
          <Segmented label="Part of the request" value={view} onChange={onView} options={[
            { value: "conversation", label: kindOf(d) === "decision" ? "Questions" : "Conversation" }, { value: "tools", label: "Tools", count: tools || null },
            { value: "request", label: raw ? "Raw request" : "Request" }, { value: "response", label: raw ? "Raw response" : "Response" }]} />
          {roomy ? actions : null}
        </div>
        {!roomy && actions ? <div className="flex px-2 pt-2">{actions}</div> : null}
        {/* the end of the text must not lie under the round chat button */}
        <Swap id={view} order={VIEWS.indexOf(view)} className="px-4 pt-3 pb-20">
          {view === "conversation" && kindOf(d) === "decision" ? <Decision d={d} /> : view === "conversation" ? <Transcript d={d} led={ledOf(d, slot, ended)} writing={slot?.state === "decoding"} /> : view === "tools" ? <Tools d={d} /> : <Raw d={d} view={view} />}
        </Swap>
      </Follow>
    </article>
  )
}

/** The scroll area. A running request opens at its end, where it is being written; a reader left at the bottom stays there. */
export function Follow({ live, children }: { live: boolean; children: ReactNode }) {
  const box = useRef<HTMLDivElement>(null), stick = useRef(live)
  useLayoutEffect(() => { if (live && stick.current && box.current) box.current.scrollTop = box.current.scrollHeight })
  return (
    <div ref={box} data-reader tabIndex={-1} className="min-h-0 flex-1 overflow-y-auto outline-none"
      onScroll={(e) => { const el = e.currentTarget; stick.current = el.scrollTop > 0 && el.scrollHeight - el.scrollTop - el.clientHeight < 40 }}>
      {children}
    </div>
  )
}

/* ---------- the summary row ---------- */

function Stat({ label, value, note, tone }: { label: string; value: ReactNode; note?: ReactNode; tone?: string }) {
  return (
    <div className="min-w-0">
      <dt className="text-sm text-fg-3">{label}</dt>
      <dd className={cn("num text-lg font-medium", tone)}>{value}</dd>
      {note ? <dd className="num text-sm text-fg-3">{note}</dd> : null}
    </div>
  )
}

function Summary({ d, base, slot, seen, ended, state }: { d: Rec; base?: string | null; slot?: SlotRow; seen?: Seen; ended?: MetricsRequest; state: ReturnType<typeof rowState> }) {
  const c = counts(d), live = isLive(d), now = useNow(d.wallclock_s == null ? 1 : 3600), elapsed = took(d, now)
  const prompt = c.prompt ?? slot?.prompt_tokens ?? null
  const cached = c.prompt !== null ? c.cached : slot?.reused ?? null
  const rate = live ? (slot?.state === "decoding" ? slot.tok_s : null) : c.rate
  const written = live ? (slot?.generated || null) : c.out
  const led = ledOf(d, slot, ended), ranIn = ranInOf(d, slot, ended), first = d.first_token_s ?? null, decides = kindOf(d) === "decision"
  return (
    <div className="@container px-4 pt-3 pb-3.5">
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
        <h2 className="min-w-0 text-lg font-semibold break-all">{aliasName(d.model, base)}</h2>
        <Badge>{KINDS[kindOf(d)].one}{d.task ? `: ${d.task}` : ""}</Badge>
        <Status tone={state.tone} live={state.busy} className="font-medium">{state.word}</Status>
      </div>
      <p className="mt-0.5 flex flex-wrap gap-x-4 text-sm text-fg-3">
        <span>Started {when(d.started_at)}</span>
        <span className="font-mono break-all">POST {d.path}</span>
        <span>{[isNum(d.http_status) ? `HTTP ${d.http_status}` : "", d.stream ? "streamed" : "one reply"].filter(Boolean).join(", ")}</span>
        <span>id <span className="font-mono select-all">{d.id}</span></span>
        {d.session ? <Link to={`/requests/sessions/${d.session}`} className="rounded-sm underline underline-offset-3 hover:text-fg">Whole conversation</Link> : null}
      </p>
      {d.state === "error" ? (
        <div className="mt-3"><ErrorNote>{(d.error?.message ?? "The request failed").replace(/[.!?]?$/, (end) => end || ".")} It was refused after {duration(elapsed)}.</ErrorNote></div>
      ) : (
        <>
          {/* a decision writes nothing: the engine reads the prompt and looks at the odds of two words */}
          {decides ? null : <Journey r={d} slot={slot} seen={seen} now={now} />}
          <dl className="mt-2.5 grid grid-cols-3 gap-x-3 gap-y-2.5 @xl:grid-cols-5">
            <Stat label="Prompt" value={int(prompt)} note={isNum(prompt) ? "tokens" : undefined} />
            {/* a tenth near the top: 99.6% must not read as all of it */}
            <Stat label="From cache" value={isNum(prompt) ? percent(cached, prompt, isNum(cached) && cached < prompt && cached > prompt * 0.99 ? 1 : 0) : NONE} note={cached && isNum(prompt) ? `${int(cached)} tokens` : undefined} />
            {decides ? null : <><Stat label="Speed" value={isNum(rate) ? `${fixed(rate, 0)} tok/s` : NONE} note={lossyMode(slot, ended) || undefined} tone={live && isNum(rate) ? "text-ember" : undefined} />
            <Stat label="Written" value={int(written)} note={c.thinking ? `${int(c.thinking)} thinking` : written !== null ? "tokens" : undefined} />
            </>}
            <Stat label={live ? "Running for" : "Took"} value={duration(elapsed)} note={first !== null ? `first token after ${duration(first)}` : undefined} />
          </dl>
          {leftOut(slot, ended) ? <p className="mt-2.5 text-pretty text-sm text-warn">{leftOut(slot, ended)}. The engine could not follow this part of the alias's settings.</p> : null}
          {ranIn ? <ModeLine ran={ranIn} /> : null}
          {led ? <LedLine led={led} /> : null}
          {ran(ended).length ? <p className="num mt-2.5 flex flex-wrap gap-x-4 text-sm text-fg-3">{ran(ended).map((f) => <span key={f}>{f}</span>)}</p> : null}
        </>
      )}
    </div>
  )
}

/* ---------- a decision ---------- */

/** What it was about, and each question with how sure the model is of yes. */
function Decision({ d }: { d: Rec }) {
  const got = useMemo(() => decision(d), [d])
  if (!got) return <Note>The request body could not be read as a decision. It is under Raw request.</Note>
  return (
    <div className="@container flex flex-col gap-3">
      <ol className="divide-y divide-line">
        <Row who="About"><Body text={got.about || "(nothing)"} fold={FOLD} /></Row>
        {got.questions.map((q) => (
          <Row key={q.id} who="Question" sub={q.id}>
            <Body text={q.ask || q.id} fold={FOLD} />
            {q.yes || q.no ? <dl className="mt-1.5 grid gap-1 text-sm text-fg-3">{q.yes ? <div><dt className="inline font-medium">Yes: </dt><dd className="inline">{q.yes}</dd></div> : null}{q.no ? <div><dt className="inline font-medium">No: </dt><dd className="inline">{q.no}</dd></div> : null}</dl> : null}
            {q.noul !== undefined ? (
              <div className="mt-2 max-w-96">
                <p className="num font-medium">{q.noul >= 0.5 ? "Yes" : "No"}<span className="ml-2 text-sm font-normal text-fg-3">{percent(q.noul, 1, 1)} for yes</span></p>
                <Meter className="mt-1" total={1} label={`${percent(q.noul, 1, 1)} for yes`} parts={[{ label: "Yes", value: q.noul, className: "bg-ember" }]} />
              </div>
            ) : q.answer ? <pre className="mt-2 font-mono text-sm break-words whitespace-pre-wrap">{q.answer}</pre>
              : <p className="mt-2 text-sm text-fg-3">{isLive(d) ? "Being decided." : "No answer."}</p>}
          </Row>
        ))}
      </ol>
    </div>
  )
}

/* ---------- the conversation ---------- */

/** Turns longer than this start folded; the last message of the request may be longer. */
const FOLD = 900, FOLD_LAST = 3000
/** A long conversation shows its start and its end; the middle opens on request. */
const HEAD = 2, TAIL = 6

const size = (n: number) => `${int(n)} characters`

/** Text that may be long. Fenced code keeps its own look. */
const Body = memo(function Body({ text, fold, mono }: { text: string; fold: number; mono?: boolean }) {
  const [open, setOpen] = useState(false)
  const folded = !open && text.length > fold * 1.25
  const shown = folded ? text.slice(0, fold) : text
  return (
    <>
      {mono ? <pre className="font-mono text-sm break-words whitespace-pre-wrap">{shown}{folded ? "…" : ""}</pre> : (
        <div className="max-w-192 break-words whitespace-pre-wrap">
          {fenced(shown).map((part, i) => (i % 2 ? <pre key={i} className="my-2 rounded-md bg-raised px-3 py-2 font-mono text-sm whitespace-pre-wrap">{part}</pre> : <span key={i}>{part}</span>))}
          {folded ? "…" : ""}
        </div>
      )}
      {text.length > fold * 1.25 ? <Button size="sm" variant="ghost" className="mt-1 -ml-2.5" aria-expanded={!folded} onClick={() => setOpen(!open)}>{folded ? `Show all ${size(text.length)}` : "Show less"}</Button> : null}
    </>
  )
})

/** Thinking is closed until asked for. */
function Thinking({ text, note }: { text: string; note: string }) {
  const [open, setOpen] = useState(false)
  return (
    <>
      <button type="button" aria-expanded={open} onClick={() => setOpen(!open)} className="-ml-1 flex min-h-7 items-center gap-1 rounded-md pr-2 pl-1 text-fg-2 hover:bg-hover hover:text-fg">
        <IconChevronRight aria-hidden="true" className={cn("size-4 transition-transform", open && "rotate-90")} />
        {open ? "Hide" : "Show"} thinking<span className="num text-sm text-fg-3">{note}</span>
      </button>
      {open ? <div className="mt-1 border-l-2 border-line pl-3 text-fg-2"><Body text={text} fold={4000} /></div> : null}
    </>
  )
}

const TemplateLink = ({ led }: { led: Led }) => (led.name && led.name !== "draft" ? <Link to={`/thinking/${encodeURIComponent(led.name)}`} className="rounded-sm underline underline-offset-3">{led.name}</Link> : <>{ledName(led)}</>)

/** Which template leads the thinking, where it is seen at once; the conversation has its phases. */
function LedLine({ led }: { led: Led }) {
  const { picked, phase } = led, none = !!picked && !led.name
  const facts = [picked && !none ? `picked by itself${isNum(picked.p) ? `, ${percent(picked.p, 1)} sure` : ""}` : "", none ? whyNone(picked) : "", isNum(phase) ? `phase ${phase + 1} of ${led.phases.length}, ${led.phases[phase]?.text.replace(/[:.]$/, "")}` : ""].filter(Boolean)
  return (
    <p className="mt-2.5 flex flex-wrap items-center gap-x-1.5 text-sm">
      <IconBulb aria-hidden="true" className="size-4 text-fg-3" /><span className="text-fg-3">Thinking template</span>
      <span className="font-medium">{led.pending ? "is being picked" : none ? "none picked" : <TemplateLink led={led} />}</span>
      {facts.length && !led.pending ? <span className="num text-fg-3">{facts.join(", ")}</span> : null}
    </p>
  )
}

/** The mode the thinking ran in, when it was chosen here or is not the one asked for. */
function ModeLine({ ran }: { ran: RanIn }) {
  const facts = ranFacts(ran)
  return (
    <p className="mt-2.5 flex flex-wrap items-center gap-x-1.5 text-sm">
      <IconGauge aria-hidden="true" className="size-4 text-fg-3" /><span className="text-fg-3">Thinking mode</span>
      <span className="font-medium">{ranShort(ran)}</span>
      {facts.length ? <span className="num text-fg-3">{facts.join(", ")}</span> : null}
    </p>
  )
}

/** The template that led the thinking, and what each phase took of its budget. */
function LedBy({ led }: { led: Led }) {
  const facts = [`${int(led.inserts)} ${led.inserts === 1 ? "heading" : "headings"} put in`, led.self ? `${int(led.self)} the model wrote itself` : "", led.defers ? `put off ${times(led.defers)}` : "", led.capped ? "ended at the limit" : ""].filter(Boolean)
  if (led.picked && !led.name) return <div className="mb-3 max-w-120"><p className="mb-2.5">Picked none: {whyNone(led.picked)}</p><Odds picked={led.picked} /></div>
  return (
    <div className="mb-3 max-w-120">
      <p>{led.picked ? "Picked by itself:" : "Led by"} {led.name && led.name !== "draft" ? "the template " : null}<TemplateLink led={led} /></p>
      <p className="num mt-0.5 mb-2.5 text-sm text-fg-3">{facts.join(", ")}</p>
      <PhaseUse over phases={led.phases.map((p) => ({ text: p.text, budget: p.budget, used: { tokens: p.tokens, about: false } }))} />
      {led.picked ? <div className="mt-4"><Odds picked={led.picked} /></div> : null}
    </div>
  )
}

function Row({ who, sub, tone, id, children }: { who: string; sub?: string; tone?: string; id?: string; children: ReactNode }) {
  return (
    <li id={id} className="grid scroll-mt-14 gap-x-4 gap-y-1 py-3 first:pt-0 @xl:grid-cols-[6.5rem_minmax(0,1fr)]">
      <p className={cn("text-sm font-medium text-fg-2", tone)}>{who}{sub ? <span className="block font-normal break-all text-fg-3 @max-xl:ml-2 @max-xl:inline">{sub}</span> : null}</p>
      <div className="min-w-0">{children}</div>
    </li>
  )
}

/** The thinking with the engine's own tool calls where they were made. */
function Traced({ d, generating }: { d: Rec; generating: boolean }) {
  const list = useMemo(() => pieces(d), [d])
  return (
    <ol className="grid gap-2.5">
      {list.map((p, i) => {
        const now = generating && i === list.length - 1
        return <li key={i} className="min-w-0">{p.kind === "own" ? <OwnCalls step={p.step} record={p.record} live={now && p.step.ms === null} began={d.started_at + p.step.at_s} /> : now
          ? <div className="border-l-2 border-ember/50 pl-3 text-fg-2"><p className="break-words whitespace-pre-wrap">{p.text.length > 1500 ? "…" : ""}{p.text.slice(-1500)}</p><Caret /></div>
          : <Thinking text={p.text} note={p.seconds !== null ? duration(p.seconds) : size(p.text.length)} />}</li>
      })}
    </ol>
  )
}

/** Thinking, and under it what was looked up in it: that is shown without a click. */
function Thought({ text, note }: { text: string; note: string }) {
  const { calls, rest } = useLookedUp(text)
  return <>{rest ? <Thinking text={rest} note={calls.length ? `${int(rest.length)} characters` : note} /> : null}<LookedUpList calls={calls} className={rest ? "mt-2" : undefined} /></>
}

function TurnRow({ t, last }: { t: Turn; last: boolean }) {
  return (
    <Row who={t.who}>
      {t.kind === "thinking" ? <Thought text={t.text} note={size(t.text.length)} />
        : t.kind === "call" ? <><p className="font-mono text-sm font-medium">{t.name}</p>{t.text ? <div className="mt-1 border-l-2 border-line pl-3 text-fg-2"><Body text={t.text} fold={FOLD} mono /></div> : null}</>
        : t.kind === "result" ? <div className="border-l-2 border-line pl-3 text-fg-2"><Body text={t.text} fold={last ? FOLD_LAST : FOLD} mono /></div>
        : <Body text={t.text} fold={last ? FOLD_LAST : FOLD} />}
    </Row>
  )
}

function Note({ children }: { children: ReactNode }) {
  return <p className="rounded-md bg-warn/10 px-3 py-2 text-sm text-warn">{children}</p>
}

const Caret = () => <i aria-hidden="true" className="pulse-dot mt-1 block h-3.5 w-1.5 rounded-xs bg-ember" />

function Transcript({ d, led, writing }: { d: Rec; led: Led | null; writing: boolean }) {
  const [all, setAll] = useState(false)
  const conv = useMemo(() => conversation(d.input ?? "", d.input_truncated), [d.input, d.input_truncated])
  const turns = conv?.turns ?? []
  const hide = !all && turns.length > HEAD + TAIL + 2 ? turns.length - HEAD - TAIL : 0
  const row = (t: Turn, i: number) => <TurnRow key={i} t={t} last={i === turns.length - 1} />
  const live = isLive(d), generating = d.state === "generating", c = counts(d)
  const calls = d.tool_calls ?? []
  let answer = d.output ?? "", json = false
  if (answer && !live) { try { const v: unknown = JSON.parse(answer); if (v && typeof v === "object") { answer = JSON.stringify(v, null, 2); json = true } } catch { /* prose */ } }
  // where "Jump to answer" lands: the first part of the reply
  const first = d.reasoning ? "thinking" : answer ? "answer" : calls.length ? "call" : "none"
  const at = (part: string) => (part === first ? "latest" : undefined)
  const cutOut = d.output_truncated || d.reasoning_truncated || d.tool_calls_truncated
  return (
    <div className="@container flex flex-col gap-3">
      {!conv ? <Note>The request body could not be read as a conversation. It is under Raw request.</Note> : null}
      {conv?.cut ? <Note>The engine keeps the first {int(d.input?.length)} characters of a request. This conversation stops there: later messages, and any instructions sent after them, are not shown. The model received all of it.</Note> : null}
      {conv?.asked.length ? <p className="text-sm text-fg-3">The client asked for {conv.asked.join(", ")}.</p> : null}
      <ol className="divide-y divide-line">
        {hide ? (
          <>
            {turns.slice(0, HEAD).map(row)}
            <li className="py-2"><Button size="sm" onClick={() => setAll(true)}>Show {int(hide)} more messages</Button></li>
            {turns.slice(-TAIL).map((t, i) => row(t, turns.length - TAIL + i))}
          </>
        ) : turns.map(row)}
        {conv?.cut ? <li className="py-3 text-sm text-fg-3">The stored request is cut off here.</li> : null}
        {d.reasoning ? (
          <Row id={at("thinking")} who="Thinking" tone={generating && !d.output ? "text-ember" : undefined}>
            {d.steps?.length ? <>{led && !led.pending ? <LedBy led={led} /> : null}<Traced d={d} generating={generating && !d.output && !calls.length} /></> : generating && !d.output
              ? <>{led && !led.pending ? <LedBy led={led} /> : null}<div className="border-l-2 border-ember/50 pl-3 text-fg-2"><p className="break-words whitespace-pre-wrap">{d.reasoning.length > 1500 ? "…" : ""}{d.reasoning.slice(-1500)}</p><Caret /></div></>
              : <>{led ? <LedBy led={led} /> : null}<Thought text={d.reasoning} note={c.thinking ? `${int(c.thinking)} tokens` : size(d.reasoning.length)} /></>}
          </Row>
        ) : null}
        {answer ? (
          <Row id={at("answer")} who="Answer" tone={generating ? "text-ember" : "text-fg"}>
            <Body text={answer} fold={Infinity} mono={json} />{generating ? <Caret /> : null}
          </Row>
        ) : null}
        {calls.map((call, i) => (
          <Row key={i} id={i === 0 ? at("call") : undefined} who="Tool call" sub="in the answer" tone={generating && i === calls.length - 1 ? "text-ember" : "text-fg"}>
            <p className="font-mono text-sm font-medium">{call.name || "tool"}</p>
            <div className="mt-1 border-l-2 border-line pl-3 text-fg-2"><Body text={pretty(call.arguments)} fold={4000} mono /></div>
            {generating && !d.output && i === calls.length - 1 ? <Caret /> : null}
          </Row>
        ))}
        {!answer && !calls.length && !d.reasoning ? (
          <Row id={at("none")} who="Answer">
            <p className="text-fg-3">{live && writing ? "The model is writing. Text appears here once the client receives it." : live ? "Waiting for the first token." : d.state === "error" ? "None: the request failed." : "No text was recorded."}</p>
          </Row>
        ) : null}
      </ol>
      {cutOut ? <Note>The engine kept only the start of this answer. The client received all of it.</Note> : null}
    </div>
  )
}

/* ---------- tools and raw bodies ---------- */

function Tools({ d }: { d: Rec }) {
  const tools = d.tools ?? []
  if (!tools.length) return <Empty title="No tools">This request offered the model none.</Empty>
  return (
    <ul className="divide-y divide-line">
      {tools.map((t, i) => (
        <li key={i} className="py-3 first:pt-0">
          <h3 className="font-mono text-base font-medium break-all">{t.name}</h3>
          {t.description ? <p className="mt-0.5 max-w-192 text-pretty text-fg-2">{t.description}</p> : null}
          {t.params?.length ? (
            <dl className="mt-2 grid gap-1.5">
              {t.params.map((p, j) => (
                <div key={j} className="grid gap-x-4 sm:grid-cols-[11rem_minmax(0,1fr)]">
                  <dt className="font-mono text-sm break-all">{p.name}</dt>
                  <dd className="text-sm text-fg-3">{[p.type, p.required ? "required" : "optional"].filter(Boolean).join(", ")}{p.description ? <span className="block text-fg-2">{p.description}</span> : null}</dd>
                </div>
              ))}
            </dl>
          ) : <p className="mt-1 text-sm text-fg-3">No parameters.</p>}
        </li>
      ))}
    </ul>
  )
}

function Raw({ d, view }: { d: Rec; view: "request" | "response" }) {
  const body = view === "request" ? d.input ?? "" : d.response ?? ""
  const cut = view === "request" ? d.input_truncated : d.response_truncated
  if (!body) {
    return d.stream
      ? <Empty title="No single response body">The reply was streamed as events. Its text is under Conversation.</Empty>
      : <Empty title="No response yet">It is written when the request finishes.</Empty>
  }
  return (
    <div className="flex flex-col gap-3">
      {cut ? <Note>Cut short: the engine keeps the first {int(body.length)} characters of a {view}.</Note> : null}
      <pre className="font-mono text-sm break-words whitespace-pre-wrap">{pretty(body)}</pre>
    </div>
  )
}
