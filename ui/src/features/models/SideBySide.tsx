import { useEffect, useRef, useState, type FormEvent, type ReactNode } from "react"
import { IconPlayerPlay, IconPlayerStopFilled } from "@tabler/icons-react"

import { Button } from "@/components/ui/button"
import { Textarea } from "@/components/ui/fields"
import { Segmented } from "@/components/ui/segmented"
import { Sideways } from "@/components/ui/sideways"
import { int } from "@/lib/format"
import { Markdown } from "./bits"
import { errorText, type Defaults } from "./domain"
import { streamReply, type Figures } from "./stream"
import { differences, type Piece } from "./words"

/** Every speed setting off: the full model (serve/alias_check.py, `ORIGINAL`). */
const FULL: Defaults = { quality_mode: "quality", expert_mode: "full", expert_reads: "full", adaptive_k: 0, expert_prior: "off", missed_q2: "off", prompt_mode: "quality" }
/** A form's settings with what they leave out, so that the saved alias's do not step in. An unset quality mode follows the engine. */
export function asked(speed: Defaults): Defaults {
  const { quality_mode: _, ...off } = FULL
  return { ...off, expert_reads: "list", ...speed }
}
const LIMITS = ["100", "200", "400", "800"] as const
const IDEAS: [string, string][] = [
  ["Python function", "Write a Python function that merges overlapping intervals. Code only."],
  ["Multilingual", "Giải thích ngắn gọn vì sao trời xanh và hoàng hôn lại đỏ."],
  ["Reasoning", "A train leaves at 9:40 and arrives at 13:05 with two stops of 12 minutes. How long does it move? Show the steps."],
]
interface Side { text: string; state: "waiting" | "writing" | "done"; error?: string; figures?: Figures }
const WAITING: Side = { text: "", state: "waiting" }

/** One prompt answered by the full model and by these settings, one after the other, so that neither slows the other down. */
export function SideBySide({ name, speed, disabled, onBusy }: { name: string; speed: Defaults; /** Why it cannot run now. */ disabled?: string; onBusy(busy: boolean): void }) {
  const [input, setInput] = useState(""), [limit, setLimit] = useState<(typeof LIMITS)[number]>("200"), [marks, setMarks] = useState<"marks" | "text">("marks")
  const [run, setRun] = useState<{ prompt: string; speed: string; full: Side; fast: Side } | null>(null), ctl = useRef<AbortController | null>(null)
  const busy = !!run && [run.full, run.fast].some((s) => s.state !== "done"), both = !!run && !busy && !run.full.error && !run.fast.error
  useEffect(() => () => ctl.current?.abort(), [])

  const start = async (prompt: string) => {
    const text = prompt.trim(), c = new AbortController()
    if (!text || busy || disabled) return
    ctl.current = c
    setInput(text)
    setRun({ prompt: text, speed: JSON.stringify(speed), full: WAITING, fast: WAITING })
    onBusy(true)
    for (const [key, settings] of [["full", FULL], ["fast", asked(speed)]] as const) {
      const put = (v: Partial<Side>) => setRun((r) => r && { ...r, [key]: { ...r[key], ...v } })
      if (c.signal.aborted) { put({ state: "done", error: "Stopped." }); continue }
      try {
        put({ state: "writing" })
        const got = await streamReply(name, [{ role: "user", content: text }], 0, c.signal, (r) => put({ text: r.text }), { ...settings, max_tokens: Number(limit), tool_choice: "none" })
        put({ text: got.text, state: "done", figures: got.figures })
      } catch (e) {
        put({ state: "done", error: c.signal.aborted ? "Stopped." : errorText(e) })
      }
    }
    onBusy(false)
  }
  const [a, b] = both ? differences(run.full.text, run.fast.text) : [null, null]
  const same = both && run.full.text === run.fast.text
  const side = (title: string, s: Side, pieces: Piece[] | null) => (
    <Answer title={title} side={s} limit={Number(limit)}>{pieces && marks === "marks" && !same ? <Marked pieces={pieces} /> : <Markdown text={s.text} />}</Answer>
  )
  return (
    <div className="grid gap-3">
      <div>
        <h4 className="font-medium">Try a prompt on both</h4>
        <p className="text-sm text-pretty text-fg-3">The full model answers first, then these settings. Always the likeliest word, thinking and tools off.</p>
      </div>
      <form className="grid gap-2" onSubmit={(e: FormEvent) => { e.preventDefault(); e.stopPropagation(); /* it stands in the form of the alias */ void start(input) }}>
        <Textarea aria-label="Prompt for both" placeholder="Write a Python function that…" rows={2} className="min-h-16" value={input} disabled={!!disabled} onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) { e.preventDefault(); void start(input) } }} />
        <div className="flex flex-wrap items-center gap-x-3 gap-y-2">
          <Segmented<(typeof LIMITS)[number]> label="Most tokens of each answer" value={limit} onChange={setLimit} options={LIMITS.map((v) => ({ value: v, label: v }))} />
          <span className="text-sm text-fg-3">tokens at most</span>
          <span className="ml-auto">
            {busy ? <Button size="sm" onClick={() => ctl.current?.abort()}><IconPlayerStopFilled />Stop</Button>
              : <Button size="sm" type="submit" disabled={!!disabled || !input.trim()} title={disabled}><IconPlayerPlay />Compare</Button>}
          </span>
        </div>
        {!run ? <Sideways row="gap-1.5">{IDEAS.map(([label, text]) => <Button key={label} size="sm" variant="ghost" disabled={!!disabled} title={text} onClick={() => void start(text)}>{label}</Button>)}</Sideways> : null}
      </form>
      {run ? (
        <div className="@container grid gap-3">
          <div className="flex min-h-7 flex-wrap items-center justify-between gap-2">
            <p role="status" className="text-sm text-pretty text-fg-2">{busy ? (run.full.state !== "done" ? "The full model answers" : "These settings answer") : !both ? "At least one answer is not whole." : same ? "Both answers are the same, word for word." : "The answers differ where the words are marked."}</p>
            {both && !same ? <Segmented<"marks" | "text"> label="Show" value={marks} onChange={setMarks} options={[{ value: "marks", label: "Differences" }, { value: "text", label: "Formatted" }]} /> : null}
          </div>
          <div className="grid gap-4 @2xl:grid-cols-2 @2xl:gap-0 @2xl:divide-x @2xl:divide-line">
            {side("Full model", run.full, a)}
            {side("These settings", run.fast, b)}
          </div>
          {both ? <p className="text-sm text-pretty text-fg-3">
            {run.speed !== JSON.stringify(speed) ? "The settings in the form have changed since. " : ""}
            {same ? "" : "Other words are not always worse: one early change moves everything after it, and the full model does not repeat itself word for word either. "}
            The second answer finds the prompt read and its experts already on the cards: do not compare the speeds, and look at the test above for what 2-bit copies do while a prompt is read.
          </p> : null}
        </div>
      ) : null}
    </div>
  )
}

function Answer({ title, side, limit, children }: { title: string; side: Side; limit: number; children: ReactNode }) {
  const f = side.figures
  return (
    <section aria-label={title} className="min-w-0 @2xl:first:pr-4 @2xl:last:pl-4">
      <p className="mb-1.5 flex flex-wrap items-baseline justify-between gap-x-3 text-sm">
        <span className="font-medium">{title}</span>
        <span className="num text-fg-3">{f ? `${int(f.tokens)} tokens${f.tokens >= limit ? ", cut at the limit" : ""}${f.speed ? `, ${f.speed.toFixed(0)} tok/s` : ""}` : ""}</span>
      </p>
      <div tabIndex={0} aria-label={`${title}, answer`} className="max-h-96 overflow-y-auto [overflow-wrap:anywhere]">
        {side.text ? children : side.state === "done" ? null : <p className={side.state === "writing" ? "pulse-dot text-sm text-ember" : "text-sm text-fg-3"}>{side.state === "writing" ? "Reading the prompt" : "Comes next"}</p>}
        {side.error ? <p className={side.error === "Stopped." ? "text-sm text-fg-3" : "text-sm text-err"}>{side.error}</p> : null}
      </div>
    </section>
  )
}

function Marked({ pieces }: { pieces: Piece[] }) {
  return <pre className="font-mono text-sm whitespace-pre-wrap">{pieces.map((p, i) => (p.same || !p.text.trim() ? <span key={i} className={p.same ? "text-fg-2" : undefined}>{p.text}</span> : <mark key={i} className="rounded-sm bg-hover text-fg underline decoration-fg-3 underline-offset-4">{p.text}</mark>))}</pre>
}
