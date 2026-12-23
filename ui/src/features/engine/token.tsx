/** The Hugging Face token the server downloads with. It is written, checked and removed here, and never shown. */
import { useState, type FormEvent } from "react"

import { api, ApiError } from "@/api/client"
import { Status } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Field, Input } from "@/components/ui/fields"
import { Confirm } from "@/components/ui/overlay"
import { ErrorNote, Panel, Skeleton } from "@/components/ui/panel"
import { toast } from "@/components/ui/toast"
import { isNum } from "@/lib/format"
import { usePoll } from "@/lib/usePoll"
import { message } from "./copy"

interface Secret { set: boolean; hint?: string | null; checked?: number | string | boolean | null; user_ok?: boolean | null }
const NAME = "hf-token"

export const useHubToken = () => usePoll("engine-secrets", async () => ((await api.control.secrets()) as Record<string, Secret>)[NAME] ?? { set: false }, { intervalMs: 60_000 })
// the hint is the token's last characters, with or without a lead of dots
export function tokenText(s: Secret | undefined): string {
  const tail = (s?.hint ?? "").replace(/^[.…*]+/, "")
  return !s ? "" : s.set ? `Token set${tail ? `, ends in ${tail}` : ""}` : "No token set"
}

export function HubToken() {
  const feed = useHubToken()
  const [value, setValue] = useState(""), [busy, setBusy] = useState(""), [error, setError] = useState(""), [removing, setRemoving] = useState(false)
  const title = "Hugging Face token", note = "For gated datasets, adapters and skills"
  if (feed.error instanceof ApiError && feed.error.status === 404) {
    return <Panel title={title}><p className="text-sm text-fg-3">This server cannot keep a token. A newer engine server takes one here.</p></Panel>
  }
  const secret = feed.data
  if (!secret) {
    return <Panel title={title}>{feed.error ? <ErrorNote action={<Button size="sm" onClick={feed.refresh}>Retry</Button>}>The token could not be read: {message(feed.error)}</ErrorNote> : <Skeleton className="h-16" />}</Panel>
  }
  const run = async (what: string, go: () => Promise<unknown>, said?: string) => {
    setBusy(what); setError("")
    try { await go(); if (said) toast(said); feed.refresh() } catch (e) { setError(message(e)) } finally { setBusy("") }
  }
  const save = (e: FormEvent) => {
    e.preventDefault()
    const token = value.trim()
    if (token) void run("save", async () => { await api.control.setSecret({ [NAME]: token }); setValue("") }, "Saved the token")
  }
  const checked = secret.user_ok === true ? "Hugging Face accepted it" : secret.user_ok === false ? "Hugging Face refused it" : "Not checked yet"
  return (
    <Panel title={title} note={note}>
      <div className="flex flex-col gap-3">
        <p role="status" className="flex flex-wrap items-center gap-x-3 gap-y-1">
          <Status tone={!secret.set ? "neutral" : secret.user_ok === false ? "err" : "ok"} className="whitespace-normal">
            {tokenText(secret)}
          </Status>
          {secret.set ? <span className="text-sm text-fg-3">{checked}{isNum(secret.checked) ? `, ${new Date(secret.checked * 1000).toLocaleString()}` : ""}</span> : null}
        </p>
        <form onSubmit={save} className="flex flex-wrap items-end gap-2">
          <Field label={secret.set ? "New token" : "Token"} hint="Kept on the server in a private file and sent only to huggingface.co. A read token is enough." className="min-w-56 flex-1">
            {(c) => <Input {...c} type="password" autoComplete="new-password" spellCheck={false} className="font-mono text-sm" value={value} onChange={(e) => setValue(e.target.value)} />}
          </Field>
          <Button type="submit" className="mb-6.5" disabled={!value.trim() || !!busy}>{secret.set ? "Replace token" : "Set token"}</Button>
        </form>
        {secret.set ? (
          <div className="flex flex-wrap gap-2">
            <Button size="sm" disabled={!!busy} onClick={() => void run("check", () => api.control.checkSecrets())}>{busy === "check" ? "Asking Hugging Face…" : "Check token"}</Button>
            <Button size="sm" variant="ghost" disabled={!!busy} onClick={() => setRemoving(true)}>Remove token</Button>
          </div>
        ) : null}
        {error ? <ErrorNote>{error}</ErrorNote> : null}
      </div>
      {removing ? <Confirm open onOpenChange={setRemoving} title="Remove the Hugging Face token?" action="Remove token"
        description="Downloads go on without it. Gated datasets and adapters cannot be fetched until a token is set again."
        onConfirm={async () => { await api.control.setSecret({ [NAME]: null }); feed.refresh() }} /> : null}
    </Panel>
  )
}
