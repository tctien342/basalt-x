/** Runs the code as it stands in the editor, saved or not, with a field for every parameter. */
import { IconPlayerStopFilled } from "@tabler/icons-react"

import { Outcome, Progress } from "@/components/motion"
import { Button } from "@/components/ui/button"
import { Field, Input, Textarea } from "@/components/ui/fields"
import { Select } from "@/components/ui/select"
import { ErrorNote, Panel } from "@/components/ui/panel"
import { usePoll } from "@/lib/usePoll"
import { duration } from "@/lib/format"
import { Text, took } from "./bits"
import { keptText, lineAt, resultText, type Param, type Tried } from "./domain"

/** `of`: the code it ran. */
export interface Shown { got: Tried; of: string }

/** How long a run has taken so far. */
function Running({ since, stop }: { since: number; stop(): void }) {
  const { data: now } = usePoll("tool-try-clock", async () => Date.now(), { intervalMs: 250 }), s = Math.max(0, ((now ?? since) - since) / 1000)
  return (
    <div className="flex flex-col gap-3">
      <Progress value={null} label="Trying the tool" />
      <div className="flex min-h-7.5 items-center justify-between gap-3"><p role="timer" className="num">Running for {s < 60 ? `${s.toFixed(1)} s` : duration(s)}</p><Button size="sm" onClick={stop}><IconPlayerStopFilled />Stop</Button></div>
    </div>
  )
}

export function TryTool({ params, values, set, errors, shown, stale, since, failed, blocked, run, stop, repair }: {
  params: Param[]; values: Record<string, string>; set(name: string, value: string): void; errors: Record<string, string>
  shown: Shown | null; stale: boolean; /** When the run began that is on its way. */ since: number | null; failed: string; /** Why it cannot run. */ blocked: string; run(): void; stop(): void
  /** Has the assistant look at the error; null while it cannot. */ repair: (() => void) | null
}) {
  const busy = since !== null
  return (
    <Panel title="Try it" note="On a copy of its state. Nothing is saved.">
      <form noValidate onSubmit={(e) => { e.preventDefault(); if (!busy && !blocked) run() }} className="flex flex-col gap-3">
        {params.length ? params.map((p, i) => (
          <Field key={`${i} ${p.name}`} label={<span className="font-mono">{p.name || `parameter ${i + 1}`}{p.required ? "" : <span className="font-sans font-normal text-fg-3"> optional</span>}</span>} hint={p.about || undefined} error={errors[p.name]}>
            {(c) => {
              const value = values[p.name] ?? "", put = (v: string) => set(p.name, v)
              if (p.type === "boolean" || p.choices) return (
                <Select {...c} className="w-full" value={value} onChange={put} options={[
                  { value: "", title: p.required ? "Choose…" : "Leave out", about: p.required ? undefined : "The tool runs without it." },
                  ...(p.type === "boolean" ? [{ value: "true", title: "Yes" }, { value: "false", title: "No" }] : p.choices!.map((x) => ({ value: String(x), title: String(x) })))]} />
              )
              return p.type === "string" ? <Textarea {...c} rows={1} className="field-sizing-content max-h-48 min-h-9 resize-none py-1.5" value={value} onChange={(e) => put(e.target.value)} />
                : <Input {...c} inputMode={p.type === "integer" ? "numeric" : "decimal"} className="num" value={value} onChange={(e) => put(e.target.value)} />
            }}
          </Field>
        )) : <p className="text-sm text-fg-3">It takes no parameters.</p>}
        <div className="flex flex-wrap items-center gap-3"><Button type="submit" disabled={busy || !!blocked}>Try it</Button>{blocked ? <p className="min-w-0 flex-1 text-sm text-pretty text-warn">{blocked}</p> : null}</div>
      </form>
      {busy || failed || shown ? (
        <section id="outcome" aria-label="What came out" className="mt-4 flex scroll-mb-28 min-h-24 flex-col gap-3 border-t border-line pt-3">
          {busy ? <Running since={since} stop={stop} /> : failed ? failed.startsWith("Stopped") ? <p role="status" className="num text-fg-2">{failed}</p> : <ErrorNote>{failed}</ErrorNote> : <Result {...shown!} stale={stale} repair={repair} />}
        </section>
      ) : null}
    </Panel>
  )
}

function Result({ got: t, of, stale, repair }: Shown & { stale: boolean; repair: (() => void) | null }) {
  const line = lineAt(of, t.line), out = resultText(t.result), own = keptText(t.state), all = keptText(t.shared)
  return (
    <>
      <p role="status" className="num flex flex-wrap items-center gap-2"><Outcome key={`${t.ok} ${t.ms}`} ok={t.ok} />{t.ok ? "Worked" : "Failed"} after {took(t.ms)}{stale ? <span className="text-sm text-warn">The tool has changed since.</span> : null}</p>
      {t.error ? <Text label={t.line ? `Error in line ${t.line}` : "Error"} tone="err">{line ? `${line}\n\n${t.error}` : t.error}</Text> : null}
      {!t.ok && !stale && repair ? <Button variant="primary" className="self-start" onClick={repair}>Have the assistant repair it</Button> : null}
      {out ? <Text label="Result">{out}</Text> : t.ok ? <p className="text-sm text-fg-3">It gave nothing back: the model would get an empty result.</p> : null}
      {own ? <Text label="It would have kept in its state">{own}</Text> : null}
      {all ? <Text label="It would have changed in the shared state">{all}</Text> : null}
      {t.stdout ? <Text label="Printed, for the log only">{t.stdout}</Text> : null}
    </>
  )
}
