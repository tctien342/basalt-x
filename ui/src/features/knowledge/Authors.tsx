/** Who writes the learning text and who checks it: the engine here, or an OpenAI-compatible endpoint of the owner. */
import { useState } from "react"

import { api } from "@/api/client"
import { Button } from "@/components/ui/button"
import { Field, Input, Select } from "@/components/ui/fields"
import { Modal } from "@/components/ui/overlay"
import { ErrorNote, Panel } from "@/components/ui/panel"
import { toast } from "@/components/ui/toast"
import { errorText } from "@/features/models/domain"
import { fieldErrors } from "@/features/train/domain"
import { authorText, count, tryText, type Author, type AuthorRole, type EndpointLook, type EndpointTry, type Overview } from "./domain"

const ROLES: { role: AuthorRole; label: string; does: string }[] = [
  { role: "writer", label: "Writer", does: "picks the facts and writes the sentences and questions" },
  { role: "checker", label: "Checker", does: "compares every fact with its page and answers the questions" },
]

/** Nothing on a server that takes no other model. */
export function Authors({ models, refresh }: { models: Overview["models"]; refresh(): void }) {
  const [open, setOpen] = useState<AuthorRole | null>(null)
  if (!models) return null
  const same = authorText(models.writer) === authorText(models.checker)
  return (
    <Panel title="Who writes the learning text" note="For all sources, from the next writing on">
      <dl className="divide-y divide-line">
        {ROLES.map(({ role, label, does }) => (
          <div key={role} className="flex flex-wrap items-center gap-x-3 gap-y-1 py-2.5 first:pt-0 last:pb-0">
            <dt className="w-20 font-medium">{label}</dt>
            <dd className="min-w-48 flex-1 [overflow-wrap:anywhere]">{authorText(models[role])}<span className="block text-sm text-fg-3">It {does}.</span></dd>
            <Button size="sm" onClick={() => setOpen(role)} aria-label={`Change the ${role}`}>Change</Button>
          </div>
        ))}
      </dl>
      {same ? <p className="mt-2 text-sm text-pretty text-fg-3">One model does both. Another model as the checker finds more of the writer's mistakes.</p> : null}
      {open ? <AuthorDialog role={open} now={models[open]} onClose={() => setOpen(null)} refresh={refresh} /> : null}
    </Panel>
  )
}

function AuthorDialog({ role, now, onClose, refresh }: { role: AuthorRole; now: Author | null; onClose(): void; refresh(): void }) {
  const [other, setOther] = useState(!!now), [url, setUrl] = useState(now?.url ?? ""), [key, setKey] = useState(""), [model, setModel] = useState(now?.model ?? ""), [calls, setCalls] = useState(String(now?.calls ?? 2))
  const [thinking, setThinking] = useState(now?.thinking ?? null), [temperature, setTemperature] = useState(now?.temperature?.toString() ?? "")
  const [look, setLook] = useState<EndpointLook | null>(null), [tried, setTried] = useState<EndpointTry | null>(null)
  const [busy, setBusy] = useState(""), [errors, setErrors] = useState<Record<string, string>>({}), [error, setError] = useState("")
  const n = Number(calls), wrong = !Number.isInteger(n) || n < 1 || n > 16, t = Number(temperature.replace(",", ".")), badT = !(t >= 0 && t <= 2), isPublic = look ? look.public : !!now?.public && url === now.url
  // the key is sent only when one was typed: the server goes on with the one it keeps for this address
  const spec = () => ({ url: url.trim(), model, calls: n, thinking, temperature: temperature ? t : null, ...(key ? { key } : {}) })
  const run = async (what: string, go: () => Promise<void>) => {
    setBusy(what); setErrors({}); setError("")
    try { await go() } catch (e) {
      const fields = Object.fromEntries(Object.entries(fieldErrors(e)).map(([k, v]) => [k.replace(/^\w+\./, ""), v]))
      setErrors(fields)
      if (!Object.keys(fields).length) setError(errorText(e))
    } finally { setBusy("") }
  }
  const find = () => run("look", async () => {
    const got = (await api.knowledge.models("look", { url: url.trim(), ...(key ? { key } : {}) })) as EndpointLook
    setLook(got); setUrl(got.url); setCalls(String(got.calls)); setThinking(got.thinking); setTemperature(got.temperature?.toString() ?? ""); setTried(null)
    if (!got.models.some((m) => m.id === model && !m.refused)) setModel(got.models.find((m) => !m.refused)?.id ?? "")
  })
  const save = () => run("save", async () => {
    await api.knowledge.models("", { [role]: other ? spec() : null })
    toast(`Changed the ${role}`); refresh(); onClose()
  })
  const change = (value: string) => { setUrl(value); setLook(null); setTried(null); setModel("") }
  return (
    <Modal open onOpenChange={(o) => { if (!o) onClose() }} title={role === "writer" ? "Who writes" : "Who checks"} description="A model by Anthropic is refused: its output must not train another model."
      footer={<><Button onClick={onClose}>Cancel</Button><Button variant="primary" disabled={!!busy || (other && (!model || wrong || badT))} onClick={() => void save()}>Save</Button></>}>
      <div className="flex flex-col gap-4">
        <Field label="Model">
          {(c) => <Select {...c} value={other ? "other" : "here"} onChange={(e) => setOther(e.target.value === "other")}><option value="here">This engine</option><option value="other">Another server (OpenAI-compatible)</option></Select>}
        </Field>
        {other ? <>
          <form className="flex flex-col gap-4" onSubmit={(e) => { e.preventDefault(); if (url.trim()) void find() }}>
            <Field label="Address" error={errors.url} hint="Such as http://192.168.1.20:8080">
              {(c) => <Input {...c} spellCheck={false} value={url} onChange={(e) => change(e.target.value)} />}
            </Field>
            <Field label="Key, if it wants one" error={errors.key} hint={now?.key && url === now.url ? "One is kept. Type another to replace it." : "Kept on this server in a private file and never shown again."}>
              {(c) => <Input {...c} type="password" autoComplete="new-password" spellCheck={false} value={key} onChange={(e) => setKey(e.target.value)} />}
            </Field>
            <Button type="submit" className="self-start" disabled={!url.trim() || !!busy}>{busy === "look" ? "Asking…" : "Find its models"}</Button>
          </form>
          {look || model ? <>
            <Field label="Its model" error={errors.model}>
              {(c) => (
                <Select {...c} value={model} onChange={(e) => { setModel(e.target.value); setTried(null) }}>
                  {(look?.models ?? [{ id: model, owner: "", refused: false }]).map((m) => <option key={m.id} value={m.id} disabled={m.refused}>{m.id}{m.refused ? " (refused: Claude)" : ""}</option>)}
                </Select>
              )}
            </Field>
            <Field label="Calls side by side" error={errors.calls ?? (wrong ? "A whole number from 1 to 16" : undefined)} hint={look?.slots ? `It serves ${count(look.slots, "request")} at once.` : undefined}>
              {(c) => <Input {...c} inputMode="numeric" className="w-24" value={calls} onChange={(e) => setCalls(e.target.value.trim())} />}
            </Field>
            <div className="grid gap-4 sm:grid-cols-2">
              <Field label="Thinking" error={errors.thinking} hint="gemma-4-e4b needs it on: without it most replies were cut or empty.">
                {(c) => <Select {...c} value={String(thinking)} onChange={(e) => { setThinking(e.target.value === "null" ? null : e.target.value === "true"); setTried(null) }}><option value="null">As the server does it</option><option value="true">On</option><option value="false">Off</option></Select>}
              </Field>
              <Field label="Temperature" error={errors.temperature ?? (badT ? "A number from 0 to 2" : undefined)} hint="Empty: what each step asks for.">
                {(c) => <Input {...c} inputMode="decimal" className="w-24" value={temperature} onChange={(e) => { setTemperature(e.target.value.trim()); setTried(null) }} />}
              </Field>
            </div>
            <div>
              <Button size="sm" disabled={!!busy || !model || wrong || badT} onClick={() => void run("try", async () => setTried((await api.knowledge.models("try", spec())) as EndpointTry))}>{busy === "try" ? "Reading a page…" : "Test with one page"}</Button>
              {tried ? <p role="status" className="num mt-1.5 text-sm text-pretty">{tryText(tried)}</p> : null}
            </div>
          </> : null}
          <p className={isPublic ? "text-sm text-pretty text-warn" : "text-sm text-pretty text-fg-3"}>
            {isPublic ? "This address is public: the text of your pages and uploaded files leaves your network." : "The text of your pages and uploaded files is sent to this address."} While it is away the writing waits; no other model takes over.
          </p>
        </> : null}
        {error ? <ErrorNote>{error}</ErrorNote> : null}
      </div>
    </Modal>
  )
}
