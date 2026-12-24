/** The helper model and who does which small job: this engine's aliases, or the helper. */
import { useState } from "react"
import { Link } from "react-router"

import { api, ApiError } from "@/api/client"
import { Badge, Status } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Field, Input, Select } from "@/components/ui/fields"
import { Confirm, Modal } from "@/components/ui/overlay"
import { ErrorNote, Panel, Skeleton } from "@/components/ui/panel"
import { toast } from "@/components/ui/toast"
import { usePoll } from "@/lib/usePoll"
import { message } from "./copy"
import { doer, fieldsOf, HELPER, helperText, lastText, specOf, troubleText, tryText, wrongNumbers, type Endpoint, type Fields, type HelperState, type Job, type Look, type Tried } from "./helper"

const useHelper = () => usePoll("helper", async () => (await api.helper.state()) as HelperState, { intervalMs: 15_000 })
const errorsOf = (e: unknown) => (e instanceof ApiError ? (e.data as { errors?: Record<string, string> } | null)?.errors : undefined) ?? {}

/** For the pages whose jobs these are: who does them, and the way to change it. Nothing on an older server. */
export function WhoDoes({ jobs }: { jobs: string[] }) {
  const { data } = useHelper(), rows = data?.jobs.filter((j) => jobs.includes(j.key)) ?? []
  if (!data || !rows.length) return null
  return (
    <p className="text-sm text-pretty text-fg-3">
      {rows.map((j) => `${j.label.replace(/^\w+: /, "").replace(/^./, (c) => c.toUpperCase())}: ${doer(data, j)}.`).join(" ")}{" "}
      <Link to="/engine/settings?open=helper" className="rounded-sm underline underline-offset-3 hover:text-fg">Change it on the Engine page</Link>
    </p>
  )
}

export function HelperPanel() {
  const feed = useHelper(), [open, setOpen] = useState(false), [removing, setRemoving] = useState(false), [busy, setBusy] = useState(""), [error, setError] = useState("")
  const title = "Helper model and small jobs"
  if (feed.error instanceof ApiError && feed.error.status === 404) return null
  if (!feed.data) {
    return <Panel title={title}>{feed.error ? <ErrorNote action={<Button size="sm" onClick={feed.refresh}>Retry</Button>}>The helper could not be read: {message(feed.error)}</ErrorNote> : <Skeleton className="h-40" />}</Panel>
  }
  const data = feed.data, h = data.helper
  const choose = async (j: Job, who: string) => {
    setBusy(j.key); setError("")
    try {
      await api.helper.save({ jobs: { [j.key]: who || null } })
      toast(`Changed who does ${j.label}`); feed.refresh()
    } catch (e) { setError(errorsOf(e)[j.key] ?? message(e)) } finally { setBusy("") }
  }
  return (
    <Panel title={title} note="At once, and kept after a restart">
      <div className="flex flex-wrap items-center gap-x-3 gap-y-2 border-b border-line pb-3">
        <div className="min-w-48 flex-1">
          <Status tone={!h ? "neutral" : data.away ? "warn" : "ok"} className="font-medium whitespace-normal [overflow-wrap:anywhere]">{h ? helperText(h) : "No helper"}</Status>
          <p className="text-sm text-pretty text-fg-3">{!h ? "A second model on another server can do small jobs, so that this engine stays free." : data.away ? "It did not answer. This engine does its jobs until it is back." : `Up to ${h.calls} calls side by side.`}</p>
          {h?.public ? <p className="text-sm text-pretty text-warn">Its address is public: the notes and documents of its jobs leave your network.</p> : null}
        </div>
        <Button size="sm" onClick={() => setOpen(true)}>{h ? "Change helper" : "Set up a helper"}</Button>
        {h ? <Button size="sm" variant="ghost" onClick={() => setRemoving(true)}>Remove helper</Button> : null}
      </div>
      <ul aria-label="Who does which job" className="divide-y divide-line">
        {data.jobs.map((j) => {
          const trouble = troubleText(j), gone = j.choice && j.choice !== HELPER && !data.aliases.includes(j.choice)
          return (
            <li key={j.key} className="flex flex-wrap items-center gap-x-3 gap-y-1.5 py-2.5 last:pb-0">
              <div className="min-w-52 flex-1">
                <p className="font-medium">{j.label} {j.choice ? <Badge>Not default</Badge> : null}</p>
                <p className="text-sm text-pretty text-fg-3">{j.does}</p>
                {lastText(j) ? <p className="text-sm text-fg-3">{lastText(j)}</p> : null}
                {trouble ? <p className="text-sm text-pretty text-warn [overflow-wrap:anywhere]">{trouble}</p> : null}
                {gone ? <p className="text-sm text-pretty text-warn">{j.choice} is not served now, so {j.now} does it.</p> : null}
              </div>
              <Select aria-label={`Who does ${j.label}`} className="w-60 max-w-full" value={j.choice ?? ""} disabled={!!busy} onChange={(e) => void choose(j, e.target.value)}>
                <option value="">{j.default ? `Default: ${j.default}` : "Default: off"}</option>
                {h || j.choice === HELPER ? <option value={HELPER}>Helper{h ? `: ${h.model}` : ""}</option> : null}
                {gone ? <option value={j.choice!}>{j.choice}</option> : null}
                {data.aliases.map((a) => <option key={a} value={a}>{a}</option>)}
              </Select>
            </li>
          )
        })}
      </ul>
      {error ? <div className="mt-3"><ErrorNote>{error}</ErrorNote></div> : null}
      {open ? <HelperDialog now={h} onClose={() => setOpen(false)} refresh={feed.refresh} /> : null}
      {removing ? <Confirm open onOpenChange={setRemoving} title="Remove the helper?" action="Remove helper" description="Its address and key are forgotten, and its jobs go back to their defaults."
        onConfirm={async () => { await api.helper.save({ helper: null }); feed.refresh() }} /> : null}
    </Panel>
  )
}

function HelperDialog({ now, onClose, refresh }: { now: Endpoint | null; onClose(): void; refresh(): void }) {
  const [f, setF] = useState<Fields>(() => fieldsOf(now)), [look, setLook] = useState<Look | null>(null), [tried, setTried] = useState<Tried | null>(null)
  const [busy, setBusy] = useState(""), [errors, setErrors] = useState<Record<string, string>>({}), [error, setError] = useState("")
  const wrong = wrongNumbers(f), ready = !!f.model && !Object.keys(wrong).length && !busy, same = !!now && f.url === now.url, isPublic = look ? look.public : same && now.public
  const put = (change: Partial<Fields>) => { setF((old) => ({ ...old, ...change })); setTried(null) }
  const run = async (what: string, go: () => Promise<void>) => {
    setBusy(what); setErrors({}); setError("")
    try { await go() } catch (e) {
      const fields = errorsOf(e)
      setErrors(fields)
      if (!Object.keys(fields).length) setError(message(e))
    } finally { setBusy("") }
  }
  const find = () => run("look", async () => {
    const got = (await api.helper.look({ url: f.url.trim(), ...(f.key ? { key: f.key } : {}) })) as Look, free = got.models.filter((m) => !m.refused)
    setLook(got)
    put({ url: got.url, calls: same ? f.calls : String(got.calls), model: free.some((m) => m.id === f.model) ? f.model : free[0]?.id ?? "" })
  })
  const save = () => run("save", async () => { await api.helper.save({ helper: specOf(f) }); toast("Saved the helper"); refresh(); onClose() })
  const text = (key: "calls" | "temperature" | "top_p" | "top_k" | "max_tokens" | "seconds", label: string, hint?: string) => (
    <Field label={label} error={errors[key] ?? wrong[key]} hint={hint}>
      {(c) => <Input {...c} inputMode="decimal" value={f[key]} onChange={(e) => put({ [key]: e.target.value.trim() })} />}
    </Field>
  )
  return (
    <Modal open onOpenChange={(o) => { if (!o) onClose() }} title="Helper model" description="Any server that speaks the OpenAI API. A model by Anthropic is refused: some of its jobs write training data."
      footer={<><Button onClick={onClose}>Cancel</Button><Button variant="primary" disabled={!ready} onClick={() => void save()}>Save helper</Button></>}>
      <div className="flex flex-col gap-4">
        <form className="flex flex-col gap-4" onSubmit={(e) => { e.preventDefault(); if (f.url.trim()) void find() }}>
          <Field label="Address" error={errors.url} hint="Such as http://192.168.1.20:8080">
            {(c) => <Input {...c} spellCheck={false} value={f.url} onChange={(e) => { put({ url: e.target.value, model: "" }); setLook(null) }} />}
          </Field>
          <Field label="Token, if it wants one" error={errors.key} hint={now?.key && same ? "One is kept. Type another to replace it." : "Kept on this server in a private file and never shown again."}>
            {(c) => <Input {...c} type="password" autoComplete="new-password" spellCheck={false} value={f.key} onChange={(e) => put({ key: e.target.value })} />}
          </Field>
          <Button type="submit" className="self-start" disabled={!f.url.trim() || !!busy}>{busy === "look" ? "Asking…" : "Find its models"}</Button>
        </form>
        {look || f.model ? <>
          <Field label="Model" error={errors.model}>
            {(c) => (
              <Select {...c} value={f.model} onChange={(e) => put({ model: e.target.value })}>
                {(look?.models ?? [{ id: f.model, owner: "", refused: false }]).map((m) => <option key={m.id} value={m.id} disabled={m.refused}>{m.id}{m.refused ? " (refused: Claude)" : ""}</option>)}
              </Select>
            )}
          </Field>
          <div className="grid gap-4 sm:grid-cols-2">
            <Field label="Thinking" error={errors.thinking} hint={look?.switch ? "Its model has a switch for it." : undefined}>
              {(c) => <Select {...c} value={f.thinking} onChange={(e) => put({ thinking: e.target.value })}><option value="">As the server does it</option><option value="true">On</option><option value="false">Off</option></Select>}
            </Field>
            {text("temperature", "Temperature", "Empty: what each job asks for.")}
            {text("top_p", "Top P")}
            {text("top_k", "Top K")}
            {text("max_tokens", "Most tokens", "Of an answer. Empty: what each job asks for. Thoughts get 3,000 more.")}
            {text("seconds", "Time limit, seconds")}
            {text("calls", "Calls side by side", look?.slots ? `It serves ${look.slots} at once. All jobs share these.` : "All jobs share these.")}
          </div>
          <div>
            <Button size="sm" disabled={!ready} onClick={() => void run("try", async () => setTried((await api.helper.try(specOf(f))) as Tried))}>{busy === "try" ? "Trying…" : "Try it"}</Button>
            {tried ? <p role="status" className={tried.problem ? "num mt-1.5 text-sm text-pretty text-warn" : "num mt-1.5 text-sm text-pretty"}>{tryText(tried)}</p> : null}
          </div>
        </> : null}
        <p className={isPublic ? "text-sm text-pretty text-warn" : "text-sm text-pretty text-fg-3"}>
          {isPublic ? "This address is public: the notes and documents of its jobs leave your network." : "The notes and documents of the jobs it does are sent to this address."}
        </p>
        {error ? <ErrorNote>{error}</ErrorNote> : null}
      </div>
    </Modal>
  )
}
