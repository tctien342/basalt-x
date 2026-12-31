/** The helper model and who does which small job: this engine's aliases, or the helper. */
import { useState } from "react"
import { Link } from "react-router"

import { api, ApiError } from "@/api/client"
import { Avatar } from "@/components/avatar"
import { Badge, Status } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Field, Input } from "@/components/ui/fields"
import { ListSearch, NothingFound, useFind } from "@/components/ui/find"
import { Select } from "@/components/ui/select"
import { Confirm, Modal } from "@/components/ui/overlay"
import { ErrorNote, Panel, Skeleton } from "@/components/ui/panel"
import { toast } from "@/components/ui/toast"
import { aliasLooks, type AliasesData } from "@/features/models/domain"
import { lookOf, type Look as Avatars } from "@/lib/avatar"
import { kept } from "@/lib/find"
import { useNow } from "@/lib/useNow"
import { usePoll } from "@/lib/usePoll"
import { message } from "./copy"
import { ADVISES, ADVISOR, areaOf, doer, fieldsOf, HELPER, helperText, lastText, nameOf, ownText, specOf, troubleText, tryText, wrongNumbers, type Endpoint, type Fields, type HelperState, type Job, type Look, type Tried } from "./helper"

const useHelper = () => usePoll("helper", async () => (await api.helper.state()) as HelperState, { intervalMs: 15_000 })
const LIST = "engine-jobs", MANY = 8           // more than these can be searched
const errorsOf = (e: unknown) => (e instanceof ApiError ? (e.data as { errors?: Record<string, string> } | null)?.errors : undefined) ?? {}

/** For the pages whose jobs these are: who does them, and the way to change it. Nothing on an older server. */
export function WhoDoes({ jobs }: { jobs: string[] }) {
  const { data } = useHelper(), rows = data?.jobs?.filter((j) => jobs.includes(j.key)) ?? []
  if (!data || !rows.length) return null
  return (
    <p className="text-sm text-pretty text-fg-3">
      {rows.map((j) => `${nameOf(j)}: ${doer(data, j)}.`).join(" ")}{" "}
      <Link to="/engine/settings?open=helper" onClick={() => kept.set(LIST, areaOf(rows[0]))} className="rounded-sm underline underline-offset-3 hover:text-fg">Change it on the Engine page</Link>
    </p>
  )
}

/** The two servers of the owner's own, and what is said of each. */
type Who = "helper" | "advisor"
const SAID = {
  helper: { a: "a helper", none: "A second model on another server can do small jobs, so that this engine stays free.", title: "Helper model", refused: "some of its jobs write training data", sent: "The notes and documents of the jobs it does", removed: "its jobs go back to their defaults" },
  advisor: { a: "an advisor", none: "A stronger model on another server can review a training job or a knowledge pack before it is trained.", title: "Advisor model", refused: "its advice shapes what is trained", sent: "The settings and a few rows of what it reviews", removed: "reviews go back to the default" },
}

function Server({ who, now, away, onChange, onRemove }: { who: Who; now: Endpoint | null; away: boolean; onChange(): void; onRemove(): void }) {
  const say = SAID[who]
  return (
    <div className="flex flex-wrap items-center gap-x-3 gap-y-2 border-b border-line py-3 first:pt-0">
      <div className="min-w-48 flex-1">
        <Status tone={!now ? "neutral" : away ? "warn" : "ok"} className="font-medium whitespace-normal [overflow-wrap:anywhere]">{now ? `${who === "helper" ? "Helper" : "Advisor"}: ${helperText(now)}` : `No ${who}`}</Status>
        <p className="text-sm text-pretty text-fg-3">{!now ? say.none : away ? "It did not answer. This engine does its jobs until it is back." : who === "helper" ? `Up to ${now.calls} calls side by side.` : "Reviews training when you or the chat asks it."}</p>
        {now?.public ? <p className="text-sm text-pretty text-warn">Its address is public: {say.sent.toLowerCase()} leave your network.</p> : null}
      </div>
      <Button size="sm" onClick={onChange}>{now ? `Change ${who}` : `Set up ${say.a}`}</Button>
      {now ? <Button size="sm" variant="ghost" onClick={onRemove}>Remove {who}</Button> : null}
    </div>
  )
}

function Row({ j, data, look, now, busy, choose }: { j: Job; data: HelperState; look?: Avatars; now: number; busy: boolean; choose(who: string): void }) {
  const h = data.helper, trouble = troubleText(j, now), own = ownText(j), last = lastText(j, now), can = j.quick ? data.deciders ?? data.aliases : data.aliases
  const gone = j.choice && j.choice !== HELPER && j.choice !== ADVISOR && !data.aliases.includes(j.choice)
  return (
    <li className="flex flex-wrap items-center gap-x-3 gap-y-1.5 py-2.5">
      <div className="min-w-52 flex-1">
        <p className="font-medium">{nameOf(j)} {j.choice ? <Badge>Not default</Badge> : null}</p>
        <p className="text-sm text-pretty text-fg-3">{j.does}{own ? ` ${own}` : ""}</p>
        {last ? <p className="text-sm text-fg-3">{last}</p> : null}
        {trouble ? <p className="text-sm text-pretty text-warn [overflow-wrap:anywhere]">{trouble}</p> : null}
        {gone ? <p className="text-sm text-pretty text-warn">{j.choice} is not served now, so {doer(data, j)} does it.</p> : null}
      </div>
      <div className="flex w-68 max-w-full items-center gap-2">
        <Avatar look={look} size={24} />
        <Select aria-label={`Who does ${j.label}`} className="min-w-0 flex-1" value={j.choice ?? ""} disabled={busy} onChange={choose} options={[
          { value: "", title: `Default: ${j.default ?? (j.plain || "off")}`, about: j.default ? "As the server is set, also when that changes." : j.plain ? "As long as you pick nobody." : "Nobody does this until you pick one." },
          ...((h && j.outside !== false) || j.choice === HELPER ? [{ value: HELPER, title: `Helper${h ? `: ${h.model}` : ""}`, about: "A small model on another machine: it leaves this engine free." }] : []),
          ...(j.key === ADVISES && data.advisor ? [{ value: ADVISOR, title: `Advisor: ${data.advisor.model}`, about: "The stronger model you gave for advice." }] : []),
          ...(gone ? [{ value: j.choice!, title: j.choice!, about: "Not served now.", group: "Aliases of this engine" }] : []),
          ...can.map((a) => ({ value: a, title: a, group: "Aliases of this engine" })),
        ]} />
      </div>
    </li>
  )
}

export function HelperPanel() {
  const feed = useHelper(), [open, setOpen] = useState<Who | null>(null), [removing, setRemoving] = useState<Who | null>(null), [busy, setBusy] = useState(""), [error, setError] = useState("")
  const aliases = usePoll("models-aliases", async () => (await api.lora.aliases()) as unknown as AliasesData, { intervalMs: 10_000 }), find = useFind(LIST, false)
  const title = "Helper model and small jobs", now = useNow(10)
  if (feed.error instanceof ApiError && feed.error.status === 404) return null
  if (!feed.data) {
    return <Panel title={title}>{feed.error ? <ErrorNote action={<Button size="sm" onClick={feed.refresh}>Retry</Button>}>The helper could not be read: {message(feed.error)}</ErrorNote> : <Skeleton className="h-40" />}</Panel>
  }
  const data = feed.data, h = data.helper, looks = aliases.data ? aliasLooks(aliases.data) : null, many = data.jobs.length > MANY
  const shown = many ? data.jobs.filter((j) => find.hit([j.label, j.does, doer(data, j)])) : data.jobs
  const areas = [...new Set(shown.map(areaOf))].map((area) => ({ area, jobs: shown.filter((j) => areaOf(j) === area) }))
  const choose = async (j: Job, who: string) => {
    setBusy(j.key); setError("")
    try {
      await api.helper.save({ jobs: { [j.key]: who || null } })
      toast(`Changed who does ${j.label}`); feed.refresh()
    } catch (e) { setError(errorsOf(e)[j.key] ?? message(e)) } finally { setBusy("") }
  }
  return (
    <Panel title={title} note="At once, and kept after a restart">
      <Server who="helper" now={h} away={data.away} onChange={() => setOpen("helper")} onRemove={() => setRemoving("helper")} />
      {data.advisor === undefined ? null : <Server who="advisor" now={data.advisor} away={!!data.advisor?.away} onChange={() => setOpen("advisor")} onRemove={() => setRemoving("advisor")} />}
      <div className="flex flex-col gap-2 py-3">
        <p className="text-sm text-pretty text-fg-3">An alias you pick works with all of its own settings: thinking, adapters, experts, instructions. What a job needs to be otherwise is said there.</p>
        {many ? <ListSearch find={find} label="Search the jobs" shown={shown.length} of={data.jobs.length} /> : null}
      </div>
      {shown.length ? null : <NothingFound find={find} what="job" />}
      {areas.map(({ area, jobs }) => (
        <section key={area} aria-label={area} className="border-t border-line pt-3 pb-1">
          <h3 className="text-sm font-medium text-fg-3">{area}</h3>
          <ul className="divide-y divide-line">
            {jobs.map((j) => <Row key={j.key} j={j} data={data} look={looks && j.now ? lookOf(looks, j.now) : undefined} now={now} busy={!!busy} choose={(who) => void choose(j, who)} />)}
          </ul>
        </section>
      ))}
      {error ? <div className="mt-3"><ErrorNote>{error}</ErrorNote></div> : null}
      {open ? <ServerDialog who={open} now={(open === "helper" ? h : data.advisor) ?? null} onClose={() => setOpen(null)} refresh={feed.refresh} /> : null}
      {removing ? <Confirm open onOpenChange={(o) => { if (!o) setRemoving(null) }} title={`Remove the ${removing}?`} action={`Remove ${removing}`} description={`Its address and key are forgotten, and ${SAID[removing].removed}.`}
        onConfirm={async () => { await api.helper.save({ [removing]: null }); feed.refresh() }} /> : null}
    </Panel>
  )
}

function ServerDialog({ who, now, onClose, refresh }: { who: Who; now: Endpoint | null; onClose(): void; refresh(): void }) {
  const [f, setF] = useState<Fields>(() => fieldsOf(now)), [look, setLook] = useState<Look | null>(null), [tried, setTried] = useState<Tried | null>(null)
  const [busy, setBusy] = useState(""), [errors, setErrors] = useState<Record<string, string>>({}), [error, setError] = useState("")
  const say = SAID[who], wrong = wrongNumbers(f), ready = !!f.model && !Object.keys(wrong).length && !busy, same = !!now && f.url === now.url, isPublic = look ? look.public : same && now.public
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
  const save = () => run("save", async () => { await api.helper.save({ [who]: specOf(f) }); toast(`Saved the ${who}`); refresh(); onClose() })
  const text = (key: "calls" | "temperature" | "top_p" | "top_k" | "max_tokens" | "seconds", label: string, hint?: string) => (
    <Field label={label} error={errors[key] ?? wrong[key]} hint={hint}>
      {(c) => <Input {...c} inputMode="decimal" value={f[key]} onChange={(e) => put({ [key]: e.target.value.trim() })} />}
    </Field>
  )
  return (
    <Modal size="medium" open onOpenChange={(o) => { if (!o) onClose() }} title={say.title} description={`Any server that speaks the OpenAI API. A model by Anthropic is refused: ${say.refused}.`}
      footer={<><Button onClick={onClose}>Cancel</Button><Button variant="primary" disabled={!ready} onClick={() => void save()}>Save {who}</Button></>}>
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
              <Select {...c} value={f.model} onChange={(model) => put({ model })} options={(look?.models ?? [{ id: f.model, owner: "", refused: false }]).map((m) => ({ value: m.id, title: m.id, disabled: m.refused, about: m.refused ? "Refused: Claude must not write learning texts." : m.owner ? `From ${m.owner}` : undefined }))} />
            )}
          </Field>
          <div className="grid gap-4 sm:grid-cols-2">
            <Field label="Thinking" error={errors.thinking} hint={look?.switch ? "Its model has a switch for it." : undefined}>
              {(c) => <Select {...c} value={f.thinking} onChange={(thinking) => put({ thinking })} options={[
              { value: "", title: "As the server does it", about: "Nothing is said about it in the request." }, { value: "true", title: "On", about: "Slower, and better at judging." }, { value: "false", title: "Off", about: "Faster: it answers at once." }]} />}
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
          {isPublic ? `This address is public: ${say.sent.toLowerCase()} leave your network.` : `${say.sent} are sent to this address.`}
        </p>
        {error ? <ErrorNote>{error}</ErrorNote> : null}
      </div>
    </Modal>
  )
}
