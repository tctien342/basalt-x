/** The tokens the server downloads with. They are written, checked and removed here, and never shown. */
import { useId, useState, type FormEvent, type ReactNode } from "react"

import { api, ApiError } from "@/api/client"
import { Status } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Field, Input } from "@/components/ui/fields"
import { Confirm } from "@/components/ui/overlay"
import { ErrorNote, Skeleton } from "@/components/ui/panel"
import { toast } from "@/components/ui/toast"
import { clock, int, isNum } from "@/lib/format"
import { usePoll } from "@/lib/usePoll"
import { message } from "./copy"

interface Secret { set: boolean; hint?: string | null; checked?: number | string | boolean | null; user_ok?: boolean | null; left?: number; limit?: number; reset?: number }
interface Kind { of: string; note: string; hint: string; without: string }
/** The tokens of serve/tokens.py the server can hold; one it does not name is not shown. */
export const TOKENS: Record<string, Kind> = {
  "hf-token": {
    of: "Hugging Face", note: "For gated datasets, adapters and skills",
    hint: "Kept on the server in a private file and sent only to huggingface.co. A read token is enough.",
    without: "Downloads go on without it. Gated datasets and adapters cannot be fetched until a token is set again.",
  },
  "github-token": {
    of: "GitHub", note: "For skills and knowledge from GitHub: 5,000 requests an hour instead of 60",
    hint: "Kept on the server in a private file and sent only to api.github.com. A fine-grained token with read-only access to public repositories is enough; a private repository needs “Contents: read” for it.",
    without: "Skills and knowledge from GitHub go on with 60 requests an hour. Private repositories cannot be read until a token is set again.",
  },
}

export const useTokens = () => usePoll("engine-secrets", async () => (await api.control.secrets()) as Record<string, Secret>, { intervalMs: 60_000 })
export const tokensText = (all: Record<string, Secret> | undefined): string => {
  const set = Object.keys(TOKENS).filter((k) => all?.[k]?.set).map((k) => TOKENS[k].of)
  return !all ? "" : set.length ? `Token set for ${set.join(" and ")}` : "No token set"
}
// the hint is the token's last characters, with or without a lead of dots
export function tokenText(s: Secret | undefined): string {
  const tail = (s?.hint ?? "").replace(/^[.…*]+/, "")
  return !s ? "" : s.set ? `Token set${tail ? `, ends in ${tail}` : ""}` : "No token set"
}

export function Tokens() {
  const feed = useTokens()
  return <>{Object.keys(TOKENS).filter((k) => k === "hf-token" || feed.data?.[k]).map((k) => <Token key={k} name={k} feed={feed} />)}</>
}

const Card = ({ of, note, children }: { of: string; note?: string; children: ReactNode }) => (
  <section aria-label={`${of} token`} className="min-w-0 pt-3 not-first:mt-4 not-first:border-t not-first:border-line">
    <h4 className="font-medium">{of} token</h4>
    {note ? <p className="text-sm text-fg-3">{note}</p> : null}
    <div className="mt-2">{children}</div>
  </section>
)

function Token({ name, feed }: { name: string; feed: ReturnType<typeof useTokens> }) {
  const { of, note, hint, without } = TOKENS[name]
  const [value, setValue] = useState(""), [busy, setBusy] = useState(""), [error, setError] = useState(""), [removing, setRemoving] = useState(false)
  const id = useId()
  if (feed.error instanceof ApiError && feed.error.status === 404) {
    return <Card of={of}><p className="text-sm text-fg-3">This server cannot keep a token. A newer engine server takes one here.</p></Card>
  }
  const secret = feed.data ? feed.data[name] ?? { set: false } : null
  if (!secret) {
    return <Card of={of}>{feed.error ? <ErrorNote action={<Button size="sm" onClick={feed.refresh}>Retry</Button>}>The token could not be read: {message(feed.error)}</ErrorNote> : <Skeleton className="h-16" />}</Card>
  }
  const run = async (what: string, go: () => Promise<unknown>, said?: string) => {
    setBusy(what); setError("")
    try { await go(); if (said) toast(said); feed.refresh() } catch (e) { setError(message(e)) } finally { setBusy("") }
  }
  const save = (e: FormEvent) => {
    e.preventDefault()
    const token = value.trim()
    if (token) void run("save", async () => { await api.control.setSecret({ [name]: token }); setValue("") }, "Saved the token")
  }
  const checked = secret.user_ok === true ? `${of} accepted it` : secret.user_ok === false ? `${of} refused it` : "Not checked yet"
  return (
    <Card of={of} note={note}>
      <div className="flex flex-col gap-3">
        <p role="status" className="flex flex-wrap items-center gap-x-3 gap-y-1">
          <Status tone={!secret.set ? "neutral" : secret.user_ok === false ? "err" : "ok"} className="whitespace-normal">
            {tokenText(secret)}
          </Status>
          {secret.set ? <span className="text-sm text-fg-3">{checked}{isNum(secret.checked) ? `, ${new Date(secret.checked * 1000).toLocaleString()}` : ""}{isNum(secret.left) ? `; ${int(secret.left)} of ${int(secret.limit)} requests left until ${clock(secret.reset).slice(0, 5)}` : ""}</span> : null}
        </p>
        <form onSubmit={save} className="flex flex-wrap items-end gap-2">
          <Field label={secret.set ? "New token" : "Token"} className="min-w-56 flex-1">
            {(c) => <Input {...c} aria-describedby={id} type="password" autoComplete="new-password" spellCheck={false} className="font-mono text-sm" value={value} onChange={(e) => setValue(e.target.value)} />}
          </Field>
          <Button type="submit" disabled={!value.trim() || !!busy}>{secret.set ? "Replace token" : "Set token"}</Button>
        </form>
        <p id={id} className="-mt-1.5 text-sm text-pretty text-fg-3">{hint}</p>
        {secret.set ? (
          <div className="flex flex-wrap gap-2">
            <Button size="sm" disabled={!!busy} onClick={() => void run("check", () => api.control.checkSecrets(name))}>{busy === "check" ? `Asking ${of}…` : "Check token"}</Button>
            <Button size="sm" variant="ghost" disabled={!!busy} onClick={() => setRemoving(true)}>Remove token</Button>
          </div>
        ) : null}
        {error ? <ErrorNote>{error}</ErrorNote> : null}
      </div>
      {removing ? <Confirm open onOpenChange={setRemoving} title={`Remove the ${of} token?`} action="Remove token"
        description={without}
        onConfirm={async () => { await api.control.setSecret({ [name]: null }); feed.refresh() }} /> : null}
    </Card>
  )
}
