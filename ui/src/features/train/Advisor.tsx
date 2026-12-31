/** "Feedback from the advisor": a second model reads a training job or a knowledge source before it is trained and says what it would change. Nothing changes until the reader takes a proposal over. */
import { useEffect, useRef, useState } from "react"
import { Link } from "react-router"
import { IconMessageQuestion } from "@tabler/icons-react"

import { api } from "@/api/client"
import { Badge, Status } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Field, Textarea } from "@/components/ui/fields"
import { Sheet } from "@/components/ui/overlay"
import { ErrorNote } from "@/components/ui/panel"
import { errorText } from "@/features/models/domain"

type Severity = "must" | "should" | "could"
interface Point { severity: Severity; about: string; finding: string; advice: string; change: Record<string, unknown> | null; refused?: string }
export interface Advice { verdict: "go" | "change" | "stop"; summary: string; points: Point[]; questions: string[]; by: { model?: string; at?: string }; seconds: number }

const VERDICT = { go: ["ok", "Start it as it is"], change: ["warn", "Change something first"], stop: ["err", "Do not start this"] } as const
const WEIGHT: Record<Severity, string> = { must: "Must", should: "Should", could: "Could" }
const ORDER: Severity[] = ["must", "should", "could"]
const valueText = (v: unknown) => (Array.isArray(v) ? v.join(", ") : v === null ? "none" : String(v))
export const changeText = (change: Record<string, unknown>) => Object.entries(change).map(([k, v]) => `${k} = ${valueText(v)}`).join(", ")

/** `apply`: takes a proposed setting over; left out where it cannot be changed now. */
export function AdvisorButton({ of, id, name, apply }: { of: "job" | "source"; id: string; name: string; apply?(change: Record<string, unknown>): Promise<unknown> }) {
  const [open, setOpen] = useState(false), [question, setQuestion] = useState(""), [advice, setAdvice] = useState<Advice | null>(null)
  const [busy, setBusy] = useState(false), [error, setError] = useState(""), [taken, setTaken] = useState<Record<number, string>>({}), result = useRef<HTMLDivElement>(null)
  useEffect(() => { if (advice) result.current?.focus() }, [advice])
  const ask = async () => {
    setBusy(true); setError("")
    try {
      const body = question.trim() ? { question: question.trim() } : {}
      const got = (await (of === "job" ? api.train : api.knowledge).act(id, "advise", body)) as Advice
      setAdvice({ ...got, points: [...got.points].sort((a, b) => ORDER.indexOf(a.severity) - ORDER.indexOf(b.severity)) }); setTaken({})
    } catch (e) { setError(errorText(e)) } finally { setBusy(false) }
  }
  const take = async (i: number, change: Record<string, unknown>) => {
    setTaken((t) => ({ ...t, [i]: "busy" }))
    try { await apply!(change); setTaken((t) => ({ ...t, [i]: "done" })) } catch (e) { setTaken((t) => ({ ...t, [i]: errorText(e) })) }
  }
  return (
    <>
      <Button onClick={() => setOpen(true)}><IconMessageQuestion />Feedback from the advisor</Button>
      <Sheet open={open} onOpenChange={setOpen} title="Feedback from the advisor" description={`A second model reads ${name} as it is saved: ${of === "job" ? "the data, some rows, the settings" : "the source, its facts, the settings"}. It changes nothing.`}
        footer={<Button variant="primary" disabled={busy} onClick={() => void ask()}>{busy ? "It is reading" : advice ? "Ask again" : "Ask the advisor"}</Button>}>
        <div className="flex flex-col gap-4">
          <Field label="Your question (optional)" hint="Without one it reviews everything.">{(c) => <Textarea {...c} rows={2} maxLength={4000} value={question} onChange={(e) => setQuestion(e.target.value)} />}</Field>
          {busy ? <p role="status" className="text-sm text-pretty text-fg-3">This may take some minutes. You can close this panel; the answer stays here while the page is open.</p> : null}
          {error ? <ErrorNote>{error}</ErrorNote> : null}
          {advice ? (
            <div ref={result} tabIndex={-1} className="flex flex-col gap-3 outline-none">
              <div><Status tone={VERDICT[advice.verdict][0]} className="text-lg font-medium">{VERDICT[advice.verdict][1]}</Status><p className="mt-1 text-pretty [overflow-wrap:anywhere]">{advice.summary}</p></div>
              {advice.points.length ? (
                <ul aria-label="What it found" className="divide-y divide-line border-y border-line">{advice.points.map((p, i) => (
                  <li key={i} className="py-3 [overflow-wrap:anywhere]">
                    <p className="font-medium"><Badge>{WEIGHT[p.severity] ?? p.severity}</Badge> {p.about}</p>
                    <p className="mt-1 text-sm text-pretty text-fg-2">{p.finding}</p>
                    <p className="mt-1 text-pretty">{p.advice}</p>
                    {p.change ? (
                      <div className="mt-2 flex flex-wrap items-center gap-x-3 gap-y-1.5">
                        <code className="font-mono text-sm text-fg-2">{changeText(p.change)}</code>
                        {taken[i] === "done" ? <Status tone="ok">Saved</Status> : apply ? <Button size="sm" disabled={taken[i] === "busy"} onClick={() => void take(i, p.change!)}>Use this</Button> : null}
                        {taken[i] && taken[i] !== "done" && taken[i] !== "busy" ? <p role="alert" className="w-full text-sm text-err">{taken[i]}</p> : null}
                      </div>
                    ) : p.refused ? <p className="mt-1 text-sm text-fg-3">The value it named is not possible: {p.refused}</p> : null}
                  </li>
                ))}</ul>
              ) : null}
              {advice.questions.length ? <div><p className="font-medium">It would need to know</p><ul className="mt-1 list-disc pl-5 text-sm text-fg-2">{advice.questions.map((q) => <li key={q}>{q}</li>)}</ul></div> : null}
              <p className="text-sm text-pretty text-fg-3">By {advice.by.model ?? "the advisor"} in {Math.round(advice.seconds)} s. It is a model too: check what matters.</p>
            </div>
          ) : null}
          <p className="text-sm text-fg-3"><Link to="/engine" className="underline underline-offset-3 hover:text-fg">Choose the advisor</Link>: a model on another server, or an alias of this engine.</p>
        </div>
      </Sheet>
    </>
  )
}
