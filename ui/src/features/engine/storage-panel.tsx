/** The S3 bucket for files that an answer cannot hold (serve/file_store.py). Its two keys are variables of the store that all tools share. */
import { useState, type FormEvent } from "react"

import { api, ApiError } from "@/api/client"
import { Status } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Field, Input } from "@/components/ui/fields"
import { Confirm } from "@/components/ui/overlay"
import { ErrorNote } from "@/components/ui/panel"
import { Select } from "@/components/ui/select"
import { toast } from "@/components/ui/toast"
import { EnvironmentButton, useEnv } from "@/features/tools/Environment"
import { usePoll } from "@/lib/usePoll"
import { message } from "./copy"

interface Settings { endpoint: string; public: string; bucket: string; region: string; prefix: string; days: number; access: string; secret: string }
interface Storage extends Settings { tested: number; missing: string[] }
interface Answer { storage: Storage | null; limits: { days: number; bytes: number }; tried?: { link: boolean; why: string | null; deleted: boolean; listed?: boolean } }

const EMPTY: Settings = { endpoint: "", public: "", bucket: "", region: "us-east-1", prefix: "", days: 7, access: "", secret: "" }
const KEYS = Object.keys(EMPTY) as (keyof Settings)[]

export function FileStorage() {
  const feed = usePoll("file-storage", async () => (await api.tools.storage()) as Answer, { intervalMs: 60_000 }), env = useEnv()
  const [typed, setTyped] = useState<Partial<Record<keyof Settings, string>>>({}), [busy, setBusy] = useState(""), [removing, setRemoving] = useState(false)
  const [error, setError] = useState(""), [wrong, setWrong] = useState<Record<string, string>>({}), [tried, setTried] = useState<Answer["tried"]>()
  if (!feed.data) return feed.error && !(feed.error instanceof ApiError && feed.error.status === 404) ? <ErrorNote action={<Button size="sm" onClick={feed.refresh}>Retry</Button>}>The file storage could not be read: {message(feed.error)}</ErrorNote> : null
  const now = feed.data.storage, base = now ?? EMPTY, value = (k: keyof Settings) => typed[k] ?? String(base[k]), dirty = KEYS.some((k) => value(k) !== String(base[k]))
  const type = (k: keyof Settings, to: string) => { setTyped((t) => ({ ...t, [k]: to })); setWrong({}); setError("") }
  const run = async (what: string, go: () => Promise<unknown>, said: string) => {
    setBusy(what); setError(""); setWrong({}); setTried(undefined)
    try {
      setTried(((await go()) as Answer).tried); setTyped({}); toast(said); feed.refresh()
    } catch (e) {
      const fields = e instanceof ApiError ? (e.data as { errors?: Record<string, string> } | null)?.errors : undefined
      if (fields) setWrong(fields)
      else setError(message(e))
    }
    setBusy("")
  }
  const forever = value("days").trim() === "0", rule = JSON.stringify({ Version: "2012-10-17", Statement: [{ Effect: "Allow", Principal: { AWS: ["*"] }, Action: ["s3:GetObject"], Resource: [`arn:aws:s3:::${value("bucket").trim() || "BUCKET"}/*`] }] }, null, 2)
  const save = (e: FormEvent) => { e.preventDefault(); void run("save", () => api.tools.setStorage({ ...Object.fromEntries(KEYS.map((k) => [k, value(k).trim()])), days: Number(value("days")) }), "Saved the file storage") }
  const text = (k: keyof Settings, label: string, hint?: string, className = "min-w-56 flex-1") => <Field label={label} hint={hint} error={wrong[k]} className={className}>{(c) => <Input {...c} spellCheck={false} autoComplete="off" value={value(k)} onChange={(e) => type(k, e.target.value)} />}</Field>
  const names = (env.data?.entries ?? []).map((e) => ({ value: e.name, title: e.name, about: e.about || undefined }))
  const variable = (k: "access" | "secret", label: string) => <Field label={label} error={wrong[k]} className="min-w-56 flex-1">{(c) => <Select {...c} options={names} value={value(k)} onChange={(v) => type(k, v)} placeholder={names.length ? "Choose a variable" : "Add it under Environment first"} disabled={!names.length} />}</Field>
  return (
    <section aria-label="File storage" className="mt-4 min-w-0 border-t border-line pt-3">
      <h4 className="font-medium">File storage</h4>
      <p className="text-sm text-pretty text-fg-3">An S3 bucket, such as one on a MinIO server, for files that the model gives to a user and an answer cannot hold: archives, PDFs, long texts, and everything for an agent in a terminal. The user gets a link that ends after some days, or never. Without it a model can give pictures and texts only.</p>
      <div className="mt-2 flex flex-col gap-3">
        <div role="status">
          <Status tone={!now ? "neutral" : now.missing.length ? "warn" : "ok"} className="whitespace-normal [overflow-wrap:anywhere]">{!now ? "No file storage set" : now.missing.length ? `Not working: ${now.missing.join(", ")} is not under Environment any more` : `Set: ${now.bucket}, tested ${new Date(now.tested * 1000).toLocaleString()}`}</Status>
          {tried ? <p className="text-sm text-pretty text-fg-3">{tried.link ? "A test file was stored and its link opened." : `A test file was stored, but this server could not open its link (${tried.why}). That is fine when only users reach the address for them: open one of the links there to be sure.`}{tried.deleted ? "" : " The key may not delete, so the small test file stays in the bucket."}</p> : null}
          {tried?.listed ? <p className="text-sm text-pretty text-warn">Anybody can list this bucket and so find every file in it. Allow everybody only s3:GetObject, as in the policy below.</p> : null}
        </div>
        <form onSubmit={save} noValidate className="flex flex-col gap-3">
          <div className="flex flex-wrap items-start gap-2">{text("endpoint", "Address", "Where this server reaches it, such as http://192.168.1.10:9000: the S3 port, not the one of the MinIO page.")}{text("public", "Address for users", "Where their browsers reach it, when that is another one. A proxy there must pass the Host on.")}</div>
          <div className="flex flex-wrap items-start gap-2">{variable("access", "Access key")}{variable("secret", "Secret key")}<span className="self-start sm:pt-6.5"><EnvironmentButton /></span></div>
          <div className="flex flex-wrap items-start gap-2">{text("bucket", "Bucket", "It has to be there already.")}{text("prefix", "Folder in it", "Optional, such as basalt/files.")}</div>
          <div className="flex flex-wrap items-start gap-2">{text("region", "Region", "MinIO takes us-east-1.", "min-w-32 flex-1")}{text("days", "Links work for (days)", `1 to ${feed.data.limits.days}, or 0: they never end`, "min-w-32 flex-1")}</div>
          {forever ? (
            <div className="min-w-0 text-sm text-pretty text-fg-3">
              <p>S3 signs a link for 7 days at most, so one that never ends is a plain link: whoever has it can open the file, for as long as the file is there. The names cannot be guessed. The bucket needs this policy, which lets everybody read a file but not list them:</p>
              <pre tabIndex={0} aria-label="Bucket policy" className="mt-1 max-h-56 overflow-auto rounded-md border border-line bg-surface p-2 font-mono text-xs text-fg-2">{rule}</pre>
            </div>
          ) : null}
          <div className="flex flex-wrap gap-2">
            <Button type="submit" size="sm" disabled={!!busy || !value("endpoint").trim() || !value("bucket").trim() || !value("access") || !value("secret") || (!!now && !dirty)}>{busy === "save" ? "Storing a test file…" : "Test and save"}</Button>
            {now ? <Button size="sm" disabled={!!busy || dirty || now.missing.length > 0} onClick={() => void run("test", () => api.tools.testStorage(), "Tested the file storage")}>{busy === "test" ? "Storing a test file…" : "Test again"}</Button> : null}
            {now ? <Button size="sm" variant="ghost" disabled={!!busy} onClick={() => setRemoving(true)}>Remove storage</Button> : null}
          </div>
        </form>
        <p className="text-sm text-pretty text-fg-3">The server never deletes what it stored. {forever ? "A lifecycle rule of the bucket that deletes files ends their links too." : "Give the bucket a lifecycle rule that does, after more days than the links work."}</p>
        {error ? <ErrorNote>{error}</ErrorNote> : null}
      </div>
      {removing ? <Confirm open onOpenChange={setRemoving} title="Remove the file storage?" action="Remove storage" description="Its settings are forgotten. Files in the bucket and links that were given stay."
        onConfirm={async () => { await api.tools.setStorage({ endpoint: null }); setTyped({}); setTried(undefined); feed.refresh() }} /> : null}
    </section>
  )
}
