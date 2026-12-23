/** "Prepare with Python": the script's text, kept as a draft while it is typed, what the assistant changed in it, a try on some rows with before and after, and only then its use. */
import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react"
import { cn } from "cn"

import { ApiError, api } from "@/api/client"
import { Button } from "@/components/ui/button"
import { Field, Input, Textarea } from "@/components/ui/fields"
import { Sheet } from "@/components/ui/overlay"
import { ErrorNote, Skeleton } from "@/components/ui/panel"
import { errorText } from "@/features/models/domain"
import { duration, int } from "@/lib/format"
import { WhoDoes } from "@/features/engine/helper-panel"
import { samePlace, useChanged } from "./open"
import { asksModel, checkText, costText, countsText, diffLines, isTried, RETURNS, templates, type Draft, type Place, type Script, type Try } from "./domain"

export { MovedFields } from "./Moved"
export { changed, useChanged, useOpenPage, type OpenField, type Values } from "./open"
export { askedText, countsText, sent, type Counts, type Script } from "./domain"

const SAVE_MS = 800

/** `use`: the tried script goes to work, or null: none any more. `action`: what that is called. `rows`: how many there are for it, for the estimate of what asking a model takes. */
export function ScriptSheet({ place, rows, action, use, onClose }: { place: Place; rows?: number; action: string; use(script: Script | null): Promise<void> | void; onClose(): void }) {
  const [draft, setDraft] = useState<Draft | null>(null), [text, setText] = useState(""), [workers, setWorkers] = useState(""), [most, setMost] = useState({ row: "", run: "" })
  const [busy, setBusy] = useState(""), [error, setError] = useState(""), [newer, setNewer] = useState<Draft | null>(null)
  const at = useRef(place), latest = useRef({ draft, text }), last = useRef<Promise<unknown>>(Promise.resolve())
  useLayoutEffect(() => { latest.current = { draft, text } })
  const failed = (e: unknown) => {
    const now = e instanceof ApiError && e.status === 409 ? (e.data as { draft?: Draft } | null)?.draft : undefined
    if (now) setNewer(now)
    else setError(errorText(e))
  }
  const run = async (what: string, go: () => Promise<void>) => {
    setBusy(what); setError("")
    try { await go() } catch (e) { failed(e) } finally { setBusy("") }
  }
  const load = (got: Draft) => { setDraft(got); setText(got.text); setWorkers((w) => w || String(got.kept?.workers ?? got.workers.default)); setMost((m) => (m.row ? m : { row: String(got.kept?.asks?.row ?? got.asks.row.default), run: String(got.kept?.asks?.run ?? got.asks.run.default) })); setNewer(null) }
  useEffect(() => {
    let gone = false
    void api.scripts.read({ ...at.current }).then((got) => { if (!gone) load(got as Draft) }, (e) => { if (!gone) setError(errorText(e)) })
    return () => { gone = true }
  }, [])
  // one write after the other: each is made from the version before it
  const write = useCallback((next?: string): Promise<Draft> => {
    const go = last.current.catch(() => undefined).then(async () => {
      const { draft: was, text: typed } = latest.current, now = next ?? typed
      if (next === undefined && was!.version && now === was!.text) return was!
      const got = (await api.scripts.write({ ...at.current, text: now, version: was!.version })) as Draft
      latest.current = { ...latest.current, draft: got }
      setDraft(got)
      return got
    })
    last.current = go
    return go
  }, [])
  const pending = draft?.before ?? null, unsaved = !!draft && pending === null && !newer && text !== draft.text
  useEffect(() => {
    if (!unsaved || busy || error) return
    const timer = setTimeout(() => void write().catch(failed), SAVE_MS)
    return () => clearTimeout(timer)
  }, [unsaved, text, busy, error, write])
  const open = useRef(unsaved)
  useLayoutEffect(() => { open.current = unsaved })
  useEffect(() => () => { if (open.current) void write().catch(() => undefined) }, [write])     // closed before it was kept
  useChanged((c) => {
    if (c.place && samePlace(c.place, at.current)) void api.scripts.read({ ...at.current }).then((got) => { if (open.current) setNewer(got as Draft); else load(got as Draft) }, (e) => setError(errorText(e)))
  })
  const settle = (to: string) => run("settle", async () => { load(await write(to)) })

  const outside = (v: string, r?: { min: number; max: number }) => (r && !(Number.isInteger(Number(v)) && Number(v) >= r.min && Number(v) <= r.max) ? `A whole number from ${int(r.min)} to ${int(r.max)}` : undefined)
  const n = Number(workers), asking = asksModel(text), asks = { row: Number(most.row), run: Number(most.run) }
  const off = { workers: outside(workers, draft?.workers), row: asking ? outside(most.row, draft?.asks.row) : undefined, run: asking ? outside(most.run, draft?.asks.run) : undefined }, wrong = !!(off.workers || off.row || off.run)
  const tryIt = () => run("try", async () => {
    await write()
    setDraft((await api.scripts.try({ ...place, ...(asking ? { asks } : {}) })) as Draft)
  })
  const tried = !!draft && pending === null && isTried(draft, text)
  return (
    <Sheet beside open onOpenChange={(o) => { if (!o && busy !== "use") onClose() }} className="max-w-220" title="Prepare with Python"
      description="A function of yours gets each row and returns what is learnt from it. It runs on this server with no network and no files."
      footer={draft ? <>
        {draft.kept ? <Button variant="ghost" className="mr-auto" disabled={!!busy} onClick={() => void run("use", async () => { await use(null); onClose() })}>Do without a script</Button> : null}
        <Button disabled={!!busy || !!draft.problem || !text.trim() || pending !== null || !!(off.row || off.run)} onClick={() => void tryIt()}>{busy === "try" ? "Trying…" : "Try on 20 rows"}</Button>
        <Button variant="primary" disabled={!!busy || !tried || wrong} onClick={() => void run("use", async () => { await use({ text, sha: draft.sha, workers: n, ...(asking ? { asks } : {}) }); onClose() })}>{action}</Button>
      </> : null}>
      {!draft ? error ? null : <Skeleton className="h-64" /> : (
        <div className="flex flex-col gap-4">
          {draft.problem ? <p role="alert" className="text-sm text-pretty text-warn">Not possible here: {draft.problem}.</p> : null}
          {newer ? <ErrorNote action={<Button size="sm" onClick={() => load(newer)}>Show the newer text</Button>}>The script was changed somewhere else in the meantime. Your text is still here; the newer one replaces it when you show it.</ErrorNote> : null}
          {pending !== null ? <Change before={pending} now={draft.text} busy={!!busy} settle={settle} /> : <>
            <div className="flex flex-wrap items-center gap-2 text-sm">
              <span className="text-fg-3">Start from</span>
              {templates(place.for).map((t) => <Button key={t.label} size="sm" disabled={!!busy} onClick={() => setText(t.text)}>{t.label}</Button>)}
            </div>
            <Editor text={text} setText={(v) => { setText(v); setError("") }} disabled={busy === "use"} />
          </>}
          <p className="text-sm text-pretty text-fg-3">{RETURNS[place.for]} <code className="font-mono">ask(prompt, system=None, schema=None, max_tokens=1000)</code> puts a question to a model and returns its text, or a dict when a JSON schema is given.</p>
          {asking ? <WhoDoes jobs={["data-script"]} /> : null}
          <div className="flex flex-wrap gap-x-6 gap-y-4">
            <Field label="Processes" error={off.workers} hint="So many rows are prepared side by side. The engine goes first.">
              {(c) => <Input {...c} inputMode="numeric" className="num w-24" value={workers} onChange={(e) => setWorkers(e.target.value.trim())} />}
            </Field>
            {asking ? <>
              <Field label="Questions a row" error={off.row}>
                {(c) => <Input {...c} inputMode="numeric" className="num w-24" value={most.row} onChange={(e) => setMost({ ...most, row: e.target.value.trim() })} />}
              </Field>
              <Field label="Questions in all" error={off.run} hint="The run ends there. What was answered is kept and not asked again.">
                {(c) => <Input {...c} inputMode="numeric" className="num w-28" value={most.run} onChange={(e) => setMost({ ...most, run: e.target.value.trim() })} />}
              </Field>
            </> : null}
          </div>
          {draft.last ? <Tried last={draft.last} cost={costText(draft.last, rows, asks.run)} stale={draft.last.sha !== draft.sha || text !== draft.text} /> : null}
        </div>
      )}
      {error ? <div className="mt-4"><ErrorNote>{error}</ErrorNote></div> : null}
    </Sheet>
  )
}

/** What the assistant changed, line by line, until it is taken or undone. */
function Change({ before, now, busy, settle }: { before: string; now: string; busy: boolean; settle(to: string): void }) {
  return (
    <section aria-label="Change by the assistant" className="flex flex-col gap-2">
      <div className="flex flex-wrap items-center gap-2 text-sm">
        <p role="status" className="min-w-0 flex-1">The assistant changed the script. Read it before you take it.</p>
        <Button size="sm" variant="primary" disabled={busy} onClick={() => settle(now)}>Accept</Button>
        <Button size="sm" disabled={busy} onClick={() => settle(before)}>Undo</Button>
      </div>
      <pre tabIndex={0} aria-label="The changed lines" className="m-0 h-80 overflow-auto rounded-md border border-line-strong bg-bg py-2 font-mono text-sm leading-6">
        {diffLines(before, now).map((l, i) => <span key={i} className={cn("block px-3", l.mark === "+" ? "bg-raised text-ok" : l.mark === "-" ? "text-err line-through" : "text-fg-2")}>{`${l.mark} ${l.text}`}</span>)}
      </pre>
    </section>
  )
}

function Editor({ text, setText, disabled }: { text: string; setText(v: string): void; disabled: boolean }) {
  const lines = text.split("\n").length, numbers = useRef<HTMLPreElement>(null)
  return (
    <div className="flex h-80 rounded-md border border-line-strong bg-bg font-mono text-sm leading-6 focus-within:outline-2 focus-within:outline-offset-2 focus-within:outline-ember">
      <pre ref={numbers} aria-hidden="true" className="num m-0 shrink-0 overflow-hidden border-r border-line px-2 py-2 text-right leading-6 text-fg-3 select-none">{Array.from({ length: lines }, (_, i) => i + 1).join("\n")}</pre>
      <Textarea aria-label="Script" autoFocus spellCheck={false} autoCapitalize="off" autoComplete="off" wrap="off" disabled={disabled} value={text}
        className="h-full min-w-0 flex-1 resize-none rounded-none border-0 bg-transparent px-3 py-2 font-mono text-sm leading-6 whitespace-pre focus-visible:outline-0"
        onScroll={(e) => { if (numbers.current) numbers.current.scrollTop = e.currentTarget.scrollTop }} onChange={(e) => setText(e.target.value)} />
    </div>
  )
}

const show = (row: Record<string, unknown>) => JSON.stringify(row, null, 1).split("\n").slice(1, -1).map((l) => l.slice(1)).join("\n") || "Nothing in it"

function Tried({ last: t, cost, stale }: { last: Try; cost: ReturnType<typeof costText>; stale: boolean }) {
  return (
    <section aria-label="The last try" className="flex flex-col gap-2 border-t border-line pt-3">
      <p role="status" className="num text-sm">{t.error ? "The script does not run." : `${countsText(t)}${t.seconds != null ? `, in ${duration(t.seconds)}` : ""}.`}{stale ? <span className="text-warn"> The text has changed since: try it again.</span> : null}</p>
      {t.error ? <p role="alert" className="font-mono text-sm text-err [overflow-wrap:anywhere]">{t.error}</p> : <p className={t.check?.why ? "text-sm text-pretty text-warn" : "num text-sm text-pretty text-fg-3"}>{checkText(t)}</p>}
      {cost ? <p className="num text-sm text-pretty text-fg-3">{cost.text}{cost.over ? <span className="text-warn"> That is more than the limit of questions in all: the run would end there.</span> : null}</p> : null}
      {t.rows.length ? (
        <ol aria-label="Before and after" className="divide-y divide-line border-y border-line text-sm">
          {t.rows.map((r, i) => (
            <li key={i} className="grid gap-x-4 gap-y-1 py-2 md:grid-cols-2">
              <Side label={`Row ${int(i + 1)}`} text={show(r.before)} />
              {r.error ? <div className="min-w-0"><p className="text-fg-3">Failed</p><p className="font-mono text-err [overflow-wrap:anywhere]">{r.error}</p></div>
                : r.after.length ? <Side label={r.after.length > 1 ? `Becomes ${int(r.after.length)}` : "Becomes"} text={r.after.map(show).join("\n\n")} /> : <p className="text-fg-3">Left out</p>}
            </li>
          ))}
        </ol>
      ) : null}
    </section>
  )
}
const Side = ({ label, text }: { label: string; text: string }) => <div className="min-w-0"><p className="text-fg-3">{label}</p><pre className="m-0 max-h-48 overflow-auto font-mono text-sm whitespace-pre-wrap [overflow-wrap:anywhere]">{text}</pre></div>
