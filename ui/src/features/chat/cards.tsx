/** What waits for the user in a conversation: changes to approve, together when there are several, and questions of the agent. */
import { useId, useState } from "react"
import { IconChevronRight } from "@tabler/icons-react"
import { cn } from "cn"

import { Button } from "@/components/ui/button"
import { Textarea } from "@/components/ui/fields"
import { answered, type Answer, type Question } from "./ask"
import { Files } from "./files"
import { Orb } from "./orb"
import type { Card } from "./store"
import { chat, useChat } from "./threads"
import type { Change } from "./tools"

const frame = "arrive-plate my-2 hud hud-solid p-4 text-base [--tick:linear-gradient(var(--warn),var(--warn))]"
const fold = "flex items-center gap-1.5 rounded-sm text-left text-sm text-fg-3 transition-colors hover:text-fg"

export function Code({ label, text }: { label: string; text: string }) {
  return (
    <div>
      <p className="mb-1 text-sm text-fg-3">{label}</p>
      <pre tabIndex={0} className="max-h-56 overflow-auto rounded-md bg-raised px-3 py-2 font-mono text-xs whitespace-pre-wrap [overflow-wrap:anywhere]">{text}</pre>
    </div>
  )
}

function Exact({ change }: { change: Change }) {
  const [shown, setShown] = useState(false)
  if (!change.path) return null
  return (
    <>
      <button type="button" aria-expanded={shown} onClick={() => setShown(!shown)} className={cn(fold, "mt-2")}><IconChevronRight aria-hidden="true" className={cn("size-4 transition-transform", shown && "rotate-90")} />Exact request</button>
      {shown ? <pre className="mt-2 overflow-x-auto rounded-md bg-raised px-3 py-2 font-mono text-xs">{`${change.method ?? "POST"} ${change.path}\n${JSON.stringify(change.body)}`}</pre> : null}
    </>
  )
}

function Parts({ change, doubt }: Pick<Card, "change" | "doubt">) {
  return (
    <>
      {doubt ? <p className="mt-1 text-sm text-fg-3">{doubt}</p> : null}
      {change.details?.length ? <ul className="mt-2 divide-y divide-line text-sm text-fg-2">{change.details.map((d, i) => <li key={i} className="py-1.5 [overflow-wrap:anywhere]">{d}</li>)}</ul> : null}
      {change.code?.map((c, i) => <div key={i} className="mt-2"><Code label={c.label} text={c.text} /></div>)}
      {change.files?.length ? <Files files={change.files} className="mt-2" /> : null}
      <Exact change={change} />
    </>
  )
}

export function Approval() {
  const cards = useChat((s) => s.cards)
  return cards.length > 1 ? <Several key={cards.map((c) => c.id).join()} cards={cards} /> : cards.length ? <One card={cards[0]} /> : null
}

function One({ card: { change, doubt } }: { card: Card }) {
  return (
    <section aria-label="Approval needed" className={frame}>
      <p className="flex items-center gap-2.5 font-medium text-warn"><Orb state="approval" size={26} />Waiting for your approval</p>
      <p role="alert" className="mt-2.5 text-lg text-pretty">{change.what}</p>
      <Parts change={change} doubt={doubt} />
      <div className="mt-3 flex flex-wrap items-center gap-2">
        <Button variant="primary" onClick={() => chat().decide(true)}>Approve</Button>
        <Button onClick={() => chat().decide(false)}>Decline</Button>
      </div>
    </section>
  )
}

/** Changes of one round: all are ticked, but those that cannot be taken back, which the user ticks. */
function Several({ cards }: { cards: Card[] }) {
  const [on, setOn] = useState<ReadonlySet<string>>(() => new Set(cards.filter((c) => !c.change.always).map((c) => c.id))), id = useId()
  const flip = (k: string) => setOn((was) => { const now = new Set(was); if (!now.delete(k)) now.add(k); return now })
  const final = cards.some((c) => c.change.always)
  return (
    <section aria-label="Approval needed" className={frame}>
      <p role="alert" className="flex items-center gap-2.5 font-medium text-warn"><Orb state="approval" size={26} />{cards.length} changes wait for your approval</p>
      {final ? <p className="mt-1.5 text-sm text-pretty text-fg-3">Tick the rest yourself: they cannot be undone, or need a closer look.</p> : null}
      <ul className="mt-2 divide-y divide-line">{cards.map(({ id: k, change, doubt }) => (
        <li key={k} className="flex items-start gap-3 py-2.5">
          <input id={id + k} type="checkbox" checked={on.has(k)} onChange={() => flip(k)} className="mt-1 size-4 shrink-0 accent-(--fg)" />
          <div className="min-w-0 flex-1"><label htmlFor={id + k} className="block cursor-pointer text-pretty">{change.what}</label><Parts change={change} doubt={doubt} /></div>
        </li>
      ))}</ul>
      <div className="mt-3 flex flex-wrap items-center gap-2">
        <Button variant="primary" disabled={!on.size} onClick={() => chat().decide(on)}>{on.size === cards.length ? `Approve all ${cards.length}` : `Approve ${on.size} of ${cards.length}`}</Button>
        <Button onClick={() => chat().decide(false)}>Decline all</Button>
        {on.size < cards.length ? <Button variant="ghost" onClick={() => setOn(new Set(cards.map((c) => c.id)))}>Tick all</Button> : null}
      </div>
    </section>
  )
}

export function Questions() {
  const questions = useChat((s) => s.questions)
  return questions ? <Form key={questions.map((q) => q.question).join()} questions={questions} /> : null
}

function Form({ questions }: { questions: Question[] }) {
  const [answers, setAnswers] = useState<Answer[]>(() => questions.map(() => ({ chosen: [], text: "" }))), id = useId()
  const change = (i: number, to: Partial<Answer>) => setAnswers((was) => was.map((a, k) => (k === i ? { ...a, ...to } : a)))
  const given = answers.filter(answered).length, all = questions.length
  return (
    <form aria-label="Questions for you" onSubmit={(e) => { e.preventDefault(); if (given) chat().answerQuestions(answers) }} className={frame}>
      <p role="alert" className="flex items-center gap-2.5 font-medium text-warn"><Orb state="approval" size={26} />{all === 1 ? "A question for you" : `${all} questions for you`}</p>
      {questions.map((q, i) => {
        const a = answers[i], pick = (label: string) => change(i, { chosen: a.chosen.includes(label) ? a.chosen.filter((x) => x !== label) : q.multiple ? [...a.chosen, label] : [label] })
        return (
          <fieldset key={i} className={cn("mt-3 min-w-0", i && "border-t border-line pt-3")}>
            <legend className="float-left mb-2 w-full text-lg text-pretty">{q.question}</legend>
            <div className="clear-both grid gap-1.5">
              {q.options.map((o) => (
                <label key={o.label} className={cn("flex cursor-pointer items-start gap-3 rounded-md border border-line px-3 py-2 transition-colors hover:bg-raised", a.chosen.includes(o.label) && "border-line-strong bg-raised")}>
                  {/* a chosen one can be taken back, which a radio button does not know */}
                  <input type={q.multiple ? "checkbox" : "radio"} name={`${id}${i}`} checked={a.chosen.includes(o.label)} onChange={() => pick(o.label)} onClick={() => { if (!q.multiple && a.chosen.includes(o.label)) pick(o.label) }} className="mt-1 size-4 shrink-0 accent-(--fg)" />
                  <span className="min-w-0"><span className="block [overflow-wrap:anywhere]">{o.label}</span>{o.description ? <span className="block text-sm text-pretty text-fg-3">{o.description}</span> : null}</span>
                </label>
              ))}
              <Textarea aria-label={q.options.length ? `Your own answer to: ${q.question}` : q.question} placeholder={q.options.length ? "Or in your own words" : "Your answer"} rows={q.options.length ? 1 : 2} className={cn(q.options.length && "min-h-10")} maxLength={2000} value={a.text} onChange={(e) => change(i, { text: e.target.value })} />
            </div>
          </fieldset>
        )
      })}
      <div className="mt-3 flex flex-wrap items-center gap-2">
        <Button type="submit" variant="primary" disabled={!given}>{all > 1 && given && given < all ? `Send ${given} of ${all} answers` : all > 1 ? "Send answers" : "Send answer"}</Button>
        <Button onClick={() => chat().answerQuestions(null)}>Skip</Button>
      </div>
    </form>
  )
}
