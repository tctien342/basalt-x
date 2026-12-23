/** "Prepare with Python": the script's text, a try on some rows with before and after, and only then its use. */
import { useEffect, useRef, useState } from "react"

import { ApiError, api } from "@/api/client"
import { Button } from "@/components/ui/button"
import { Field, Input, Textarea } from "@/components/ui/fields"
import { Sheet } from "@/components/ui/overlay"
import { ErrorNote, Skeleton } from "@/components/ui/panel"
import { errorText } from "@/features/models/domain"
import { duration, int } from "@/lib/format"
import { checkText, countsText, isTried, RETURNS, templates, type Draft, type Place, type Script, type Try } from "./domain"

export { countsText, type Counts, type Script } from "./domain"

/** `use`: the tried script goes to work, or null: none any more. `action`: what that is called. */
export function ScriptSheet({ place, action, use, onClose }: { place: Place; action: string; use(script: Script | null): Promise<void> | void; onClose(): void }) {
  const [draft, setDraft] = useState<Draft | null>(null), [text, setText] = useState(""), [workers, setWorkers] = useState("")
  const [busy, setBusy] = useState(""), [error, setError] = useState(""), [newer, setNewer] = useState<Draft | null>(null)
  const at = useRef(place)
  const run = async (what: string, go: () => Promise<void>) => {
    setBusy(what); setError("")
    try { await go() } catch (e) {
      const now = e instanceof ApiError && e.status === 409 ? (e.data as { draft?: Draft } | null)?.draft : undefined
      if (now) setNewer(now)
      else setError(errorText(e))
    } finally { setBusy("") }
  }
  const load = (got: Draft) => { setDraft(got); setText(got.text); setWorkers((w) => w || String(got.kept?.workers ?? got.workers.default)); setNewer(null) }
  useEffect(() => {
    let gone = false
    void api.scripts.read({ ...at.current }).then((got) => { if (!gone) load(got as Draft) }, (e) => { if (!gone) setError(errorText(e)) })
    return () => { gone = true }
  }, [])

  const n = Number(workers), wrong = !!draft && !(Number.isInteger(n) && n >= draft.workers.min && n <= draft.workers.max)
  const tryIt = () => run("try", async () => {
    let now = draft!
    if (text !== now.text || !now.version) { now = (await api.scripts.write({ ...place, text, version: now.version })) as Draft; setDraft(now) }
    setDraft((await api.scripts.try({ ...place })) as Draft)
  })
  const tried = !!draft && isTried(draft, text)
  return (
    <Sheet open onOpenChange={(o) => { if (!o && busy !== "use") onClose() }} className="max-w-220" title="Prepare with Python"
      description="A function of yours gets each row and returns what is learnt from it. It runs on this server with no network and no files."
      footer={draft ? <>
        {draft.kept ? <Button variant="ghost" className="mr-auto" disabled={!!busy} onClick={() => void run("use", async () => { await use(null); onClose() })}>Do without a script</Button> : null}
        <Button disabled={!!busy || !!draft.problem || !text.trim()} onClick={() => void tryIt()}>{busy === "try" ? "Trying…" : "Try on 20 rows"}</Button>
        <Button variant="primary" disabled={!!busy || !tried || wrong} onClick={() => void run("use", async () => { await use({ text, sha: draft.sha, workers: n }); onClose() })}>{action}</Button>
      </> : null}>
      {!draft ? error ? null : <Skeleton className="h-64" /> : (
        <div className="flex flex-col gap-4">
          {draft.problem ? <p role="alert" className="text-sm text-pretty text-warn">Not possible here: {draft.problem}.</p> : null}
          {newer ? <ErrorNote action={<Button size="sm" onClick={() => load(newer)}>Show the newer text</Button>}>The script was changed somewhere else in the meantime. Your text is still here; the newer one replaces it when you show it.</ErrorNote> : null}
          <div className="flex flex-wrap items-center gap-2 text-sm">
            <span className="text-fg-3">Start from</span>
            {templates(place.for).map((t) => <Button key={t.label} size="sm" disabled={!!busy} onClick={() => setText(t.text)}>{t.label}</Button>)}
          </div>
          <Editor text={text} setText={setText} disabled={busy === "use"} />
          <p className="text-sm text-pretty text-fg-3">{RETURNS[place.for]}</p>
          <Field label="Processes" error={wrong ? `A whole number from ${draft.workers.min} to ${draft.workers.max}` : undefined} hint="So many rows are prepared side by side. The engine goes first.">
            {(c) => <Input {...c} inputMode="numeric" className="num w-24" value={workers} onChange={(e) => setWorkers(e.target.value.trim())} />}
          </Field>
          {draft.last ? <Tried last={draft.last} stale={draft.last.sha !== draft.sha || text !== draft.text} /> : null}
        </div>
      )}
      {error ? <div className="mt-4"><ErrorNote>{error}</ErrorNote></div> : null}
    </Sheet>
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

function Tried({ last: t, stale }: { last: Try; stale: boolean }) {
  return (
    <section aria-label="The last try" className="flex flex-col gap-2 border-t border-line pt-3">
      <p role="status" className="num text-sm">{t.error ? "The script does not run." : `${countsText(t)}${t.seconds != null ? `, in ${duration(t.seconds)}` : ""}.`}{stale ? <span className="text-warn"> The text has changed since: try it again.</span> : null}</p>
      {t.error ? <p role="alert" className="font-mono text-sm text-err [overflow-wrap:anywhere]">{t.error}</p> : <p className={t.check?.why ? "text-sm text-pretty text-warn" : "num text-sm text-pretty text-fg-3"}>{checkText(t)}</p>}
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
