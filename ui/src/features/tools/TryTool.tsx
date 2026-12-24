/** Runs the code as it stands in the editor, saved or not, with a field for every parameter. */
import { Outcome, Progress } from "@/components/motion"
import { Button } from "@/components/ui/button"
import { Field, Input, Select, Textarea } from "@/components/ui/fields"
import { ErrorNote, Panel } from "@/components/ui/panel"
import { Text, took } from "./bits"
import { lineAt, resultText, type Param, type Tried } from "./domain"

/** `of`: the code it ran. */
export interface Shown { got: Tried; of: string }

export function TryTool({ params, values, set, errors, shown, stale, busy, failed, blocked, run }: {
  params: Param[]; values: Record<string, string>; set(name: string, value: string): void; errors: Record<string, string>
  shown: Shown | null; stale: boolean; busy: boolean; failed: string; /** Why it cannot run. */ blocked: string; run(): void
}) {
  return (
    <Panel title="Try" note="Nothing has to be saved first" className="lg:min-h-0" bodyClassName="lg:min-h-0 lg:overflow-y-auto">
      <form noValidate onSubmit={(e) => { e.preventDefault(); if (!busy && !blocked) run() }} className="flex flex-col gap-3">
        {params.length ? params.map((p, i) => (
          <Field key={`${i} ${p.name}`} label={<span className="font-mono">{p.name || `parameter ${i + 1}`}{p.required ? "" : <span className="font-sans font-normal text-fg-3"> optional</span>}</span>} hint={p.about || undefined} error={errors[p.name]}>
            {(c) => {
              const value = values[p.name] ?? "", put = (v: string) => set(p.name, v)
              if (p.type === "boolean" || p.choices) return (
                <Select {...c} className="w-full" value={value} onChange={(e) => put(e.target.value)}>
                  <option value="">{p.required ? "Choose…" : "Leave out"}</option>
                  {p.type === "boolean" ? <><option value="true">Yes</option><option value="false">No</option></> : p.choices!.map((x) => <option key={String(x)} value={String(x)}>{String(x)}</option>)}
                </Select>
              )
              return p.type === "string" ? <Textarea {...c} rows={1} className="field-sizing-content max-h-48 min-h-9 resize-none py-1.5" value={value} onChange={(e) => put(e.target.value)} />
                : <Input {...c} inputMode={p.type === "integer" ? "numeric" : "decimal"} className="num" value={value} onChange={(e) => put(e.target.value)} />
            }}
          </Field>
        )) : <p className="text-sm text-fg-3">It takes no parameters.</p>}
        <div className="flex flex-wrap items-center gap-3"><Button type="submit" disabled={busy || !!blocked}>{busy ? "Trying…" : "Try it"}</Button>{blocked ? <p className="min-w-0 flex-1 text-sm text-pretty text-warn">{blocked}</p> : null}</div>
      </form>
      <section aria-label="What came out" className="mt-4 flex min-h-32 flex-col gap-3 border-t border-line pt-3">
        {busy ? <Progress value={null} label="Trying the tool" /> : null}
        {failed ? <ErrorNote>It could not be tried: {failed}</ErrorNote> : null}
        {shown ? <Result {...shown} stale={stale} /> : busy || failed ? null : <p className="text-sm text-fg-3">The result, what the code printed and any error appear here.</p>}
      </section>
    </Panel>
  )
}

function Result({ got: t, of, stale }: Shown & { stale: boolean }) {
  const line = lineAt(of, t.line), out = resultText(t.result)
  return (
    <>
      <p role="status" className="num flex flex-wrap items-center gap-2"><Outcome key={`${t.ok} ${t.ms}`} ok={t.ok} />{t.ok ? "Worked" : "Failed"} after {took(t.ms)}{stale ? <span className="text-sm text-warn">The tool has changed since.</span> : null}</p>
      {t.error ? <Text label={t.line ? `Error in line ${t.line}` : "Error"} tone="err">{line ? `${line}\n\n${t.error}` : t.error}</Text> : null}
      {out ? <Text label="Result">{out}</Text> : t.ok ? <p className="text-sm text-fg-3">It gave nothing back: the model would get an empty result.</p> : null}
      {t.stdout ? <Text label="Printed, for the log only">{t.stdout}</Text> : null}
    </>
  )
}
