import { Fragment, useMemo, useState, type FormEvent } from "react"
import { Link, useNavigate } from "react-router"
import { IconAdjustmentsHorizontal, IconBinary, IconCheck, IconDots, IconDownload, IconExternalLink, IconLayersLinked, IconPencil, IconPlayerEject, IconStack2, IconTrash, IconX } from "@tabler/icons-react"
import { cn } from "cn"

import { api, ApiError } from "@/api/client"
import { useEngine } from "@/app/engine"
import { Badge, Status } from "@/components/ui/badge"
import { Outcome, Progress, Rows } from "@/components/motion"
import { Button, IconButton } from "@/components/ui/button"
import { Field, Input, Textarea } from "@/components/ui/fields"
import { ListSearch, NothingFound, useFind } from "@/components/ui/find"
import { Confirm, Menu, Modal, Sheet, type MenuItem } from "@/components/ui/overlay"
import { Empty, ErrorNote, Panel } from "@/components/ui/panel"
import { Segmented } from "@/components/ui/segmented"
import { Sideways } from "@/components/ui/sideways"
import { toast } from "@/components/ui/toast"
import { ago, bytes, familyStem } from "@/lib/format"
import {
  addBody, addErrors, adapterState, bitsOf, bitsSizes, canLoad, canRemove, canUnload, errorText, hasUpdate, inUse, isHidden, isRunning, MAX_ABOUT, newAliasWith, NO_ADD, operationTitle, roomOf, seatsLine, shortRev, showOperation, tableBytes,
  targetsSummary, undescribed, weightText, type Adapter, type AdaptersData, type AddFields, type AliasesData, type Bits,
} from "./domain"
import { useNow } from "@/lib/useNow"
import { Clamp, useMarkLive } from "./bits"
import { Strength } from "./Strength"
import { BITS_SENTENCE, BitsChoice, TableBits } from "./TableBits"

export function AdaptersView({ data, aliases, onChange, adding, setAdding }: {
  data: AdaptersData; aliases: AliasesData | undefined; onChange(): void; adding: boolean; setAdding(v: boolean): void
}) {
  const [mode, setMode] = useState<"used" | "all">("used"), [update, setUpdate] = useState<Adapter | null>(null), [dismissed, setDismissed] = useState<number | null>(null)
  const [weigh, setWeigh] = useState<Adapter | null>(null), [drop, setDrop] = useState<Adapter | null>(null)
  const live = useMarkLive(aliases?.aliases, data.adapters, onChange)
  // the hooks stand before the rows are made: the compiler keeps nothing that a hook call stands in the middle of
  // the names as one text: the set, and with it every plate, is only made again when another model is at work, not with each reading
  const { frame } = useEngine(), now = useNow(), atWork = (frame?.slots ?? []).flatMap((s) => (s.is_processing && s.model ? [s.model] : [])).join("\n")
  const working = useMemo(() => new Set(atWork.split("\n")), [atWork])
  const [word, setWord] = useState<string | null>(null), worded = data.adapters.find((a) => a.id === word)
  const writing = data.describing ?? null, blank = writing ? undescribed(data.adapters) : []
  // by id: the dialog follows the readings while the engine converts
  const [sizing, setSizing] = useState<string | null>(null), sized = data.adapters.find((a) => a.id === sizing)
  const seats = seatsLine(data.seats)
  // a search goes through all of them, also those that are not in use
  const find = useFind("adapters"), found = data.adapters.filter((a) => find.hit([a.id, a.about, a.kind, a.targets, a.changes, a.license, a.source.repo, a.source.subfolder, a.source.job, ...a.aliases]))
  const busy = isRunning(data.operation), used = data.adapters.filter(inUse), rows = find.on ? found : mode === "all" ? data.adapters : used
  const room = data.engine_up ? roomOf(data.adapters, aliases?.arena) : null
  // one scale for all plates, so that a longer bar is a larger adapter
  const top = Math.max(1, ...rows.map((a) => { const z = bitsSizes(a); return z ? Math.max(z[16], z[8]) : tableBytes(a) ?? 0 }))
  const updates = data.adapters.filter(hasUpdate).length, checked = data.checked_at ? Date.parse(data.checked_at) / 1000 : null

  const act = async (a: Adapter, verb: "load" | "unload") => {
    const done = verb === "load" ? `Loaded ${a.id}` : `Unloaded ${a.id}`
    try {
      await api.lora.adapter(a.id, verb)
      toast(done)
      onChange()
    } catch (e) {
      toast(`Could not ${verb} ${a.id}: ${errorText(e)}`, { tone: "err" })
    }
  }
  const describe = async () => {
    try { await api.lora.describe({}); onChange() } catch (e) { toast(`Could not write descriptions: ${errorText(e)}`, { tone: "err" }) }
  }
  const check = async () => {
    try { await api.lora.check(); setDismissed(null); onChange() } catch (e) { toast(`Could not check for updates: ${errorText(e)}`, { tone: "err" }) }
  }

  return (
    <div className="flex flex-col gap-4">
      {data.engine_up ? null : <ErrorNote>The engine is not up, so what is on the cards is unknown.</ErrorNote>}
      {data.operation && data.operation.id !== dismissed && showOperation(data.operation, now * 1000) ? <OperationStrip op={data.operation} onClose={() => setDismissed(data.operation!.id)} /> : null}
      <div className="flex flex-wrap items-center gap-x-3 gap-y-2">
        {data.adapters.length ? <ListSearch find={find} label="Search adapters" shown={found.length} of={data.adapters.length} className="sm:w-80" /> : null}
        <Segmented<"used" | "all"> label="Which adapters" value={find.on ? "all" : mode} onChange={(m) => { find.set(""); setMode(m) }} options={[{ value: "used", label: "In use", count: used.length }, { value: "all", label: "All", count: data.adapters.length }]} />
        <p className="text-sm text-fg-3">{[seats, updates ? `${updates} ${updates === 1 ? "update" : "updates"} available` : "", checked ? `checked ${ago(checked, now)}` : "never checked for updates"].filter(Boolean).join(", ").replace(/^./, (c) => c.toUpperCase())}</p>
        {(blank.length && !find.on) || writing?.length ? (
          <Button size="sm" className="ml-auto" disabled={!!writing?.length} onClick={() => void describe()}>
            {writing?.length ? `Writing ${writing.length} ${writing.length === 1 ? "description" : "descriptions"}…` : `Describe ${blank.length} ${blank.length === 1 ? "adapter" : "adapters"}`}
          </Button>
        ) : null}
        <Button size="sm" className={cn(!((blank.length && !find.on) || writing?.length) && "ml-auto")} disabled={busy} onClick={() => void check()}>Check for updates</Button>
      </div>
      {room && room.parts.length ? <Room room={room} working={new Set(data.adapters.filter((a) => a.aliases.some((n) => working.has(n))).map((a) => a.id))} /> : null}
      {rows.length === 0 ? (
        <Panel>{find.on ? <NothingFound find={find} what="adapter">Names, descriptions, where they come from and the aliases that use them are searched.</NothingFound> : <Empty icon={<IconStack2 />} title={data.adapters.length ? "No adapter is in use" : "The library is empty"}>{data.adapters.length ? "All shows the planned and removed ones." : "Add an adapter from Hugging Face to build aliases with it."}</Empty>}</Panel>
      ) : (
        <ul className="grid items-start gap-4 xl:grid-cols-2">
          {rows.map((a) => <Plate key={a.id} a={a} busy={busy} base={aliases?.base} hidden={isHidden(a, aliases?.aliases)} top={top} atWork={a.aliases.filter((n) => working.has(n)).length > 0} writing={!!writing?.includes(a.id)} failed={data.describe_errors?.[a.id]}
            onWords={() => setWord(a.id)} onStatus={(status) => live.mark([a.id], status)} onUpdate={() => setUpdate(a)} onStrength={() => setWeigh(a)} onBits={() => setSizing(a.id)} onRemove={() => setDrop(a)} onAct={act} />)}
        </ul>
      )}
      <AddSheet open={adding} onOpenChange={setAdding} data={data} aliases={aliases} onStarted={() => { setDismissed(null); onChange() }} />
      {update ? <Confirm open onOpenChange={(o) => { if (!o) setUpdate(null) }} title={`Update ${update.id}?`} danger={false} action="Update adapter"
        description={`From ${shortRev(update.revision)} to ${shortRev(update.update.latest)}. The new version is downloaded, checked and tested on a hidden alias before any alias switches to it. If anything fails, the old version stays.`}
        onConfirm={async () => { await api.lora.adapter(update.id, "update"); setDismissed(null); onChange() }} /> : null}
      {live.dialog}
      {weigh ? <StrengthModal a={weigh} onClose={() => setWeigh(null)} onSaved={onChange} /> : null}
      {worded ? <AboutModal key={worded.id} a={worded} canWrite={!!writing && worded.source.type === "hf" && inUse(worded)} writing={!!writing?.includes(worded.id)}
        failed={data.describe_errors?.[worded.id]} onClose={() => setWord(null)} onSaved={onChange} /> : null}
      {sized ? <TableBits key={sized.id} a={sized} operation={data.operation} onClose={() => setSizing(null)} onStarted={() => { setDismissed(null); onChange() }} /> : null}
      {drop ? <RemoveDialog a={drop} onClose={() => setDrop(null)} onStarted={() => { setDismissed(null); onChange() }} /> : null}
    </div>
  )
}

/** The default strength: what every alias uses that names no weight of its own. Saved at once, with Undo. */
function StrengthModal({ a, onClose, onSaved }: { a: Adapter; onClose(): void; onSaved(): void }) {
  const was = a.strength ?? 1, [value, setValue] = useState(was), [busy, setBusy] = useState(false), [error, setError] = useState("")
  const put = async (strength: number) => {
    const got = (await api.lora.adapter(a.id, "set", { strength })) as { aliases?: string[] }
    onSaved()
    return got.aliases ?? []
  }
  const save = async () => {
    setBusy(true); setError("")
    try {
      const changed = await put(value)
      toast(`Saved the strength of ${a.id}${changed.length ? `, which changes ${changed.join(", ")}` : ""}`,
        { action: { label: "Undo", run: () => void put(was).catch((e) => toast(`Undo failed: ${errorText(e)}`, { tone: "err" })) } })
      onClose()
    } catch (e) {
      setError(errorText(e))
    } finally {
      setBusy(false)
    }
  }
  return (
    <Modal open onOpenChange={(o) => { if (!o && !busy) onClose() }} title={`Default strength of ${a.id}`} description="Used by every alias that sets no strength of its own for it."
      footer={<><Button onClick={onClose} disabled={busy}>Cancel</Button><Button variant="primary" disabled={busy || value === was} onClick={() => void save()}>Save strength</Button></>}>
      <Strength id={a.id} value={value} usual={was} onChange={setValue} />
      {error ? <p role="alert" className="mt-2 text-sm text-err">{error}</p> : null}
    </Modal>
  )
}

/** What the adapter is for, as the console and the chat assistant say it. */
function AboutModal({ a, canWrite, writing, failed, onClose, onSaved }: { a: Adapter; canWrite: boolean; writing: boolean; failed?: string; onClose(): void; onSaved(): void }) {
  // null: untouched, so a text the model writes shows up here
  const [typed, setTyped] = useState<string | null>(null), [busy, setBusy] = useState(false), [error, setError] = useState("")
  const value = typed ?? a.about
  const run = async (work: () => Promise<unknown>, after: () => void) => {
    setBusy(true); setError("")
    try { await work(); onSaved(); after() } catch (e) { setError(errorText(e)) } finally { setBusy(false) }
  }
  return (
    <Modal open onOpenChange={(o) => { if (!o && !busy) onClose() }} title={`Description of ${a.id}`} description="One or two plain sentences. The chat assistant reads it to decide when to use the adapter."
      footer={<>
        {canWrite ? <Button className="mr-auto" disabled={busy || writing} onClick={() => void run(() => api.lora.describe({ id: a.id }), () => setTyped(null))}>{writing ? "Writing…" : "Write from the model card"}</Button> : null}
        <Button onClick={onClose} disabled={busy}>Cancel</Button>
        <Button variant="primary" disabled={busy || value.trim() === a.about} onClick={() => void run(() => api.lora.adapter(a.id, "set", { about: value.trim() }), onClose)}>Save description</Button>
      </>}>
      <Textarea aria-label={`Description of ${a.id}`} autoFocus rows={4} maxLength={MAX_ABOUT} className="field-sizing-content min-h-24" value={value} onChange={(e) => setTyped(e.target.value)} />
      {failed && !writing ? <p role="alert" className="mt-2 text-sm text-err">Could not write it: {failed}</p> : null}
      {error ? <p role="alert" className="mt-2 text-sm text-err">{error}</p> : null}
    </Modal>
  )
}

/** Names the aliases that go with the adapter; when the server expects others, it shows those and asks again. */
function RemoveDialog({ a, onClose, onStarted }: { a: Adapter; onClose(): void; onStarted(): void }) {
  const [aliases, setAliases] = useState(a.aliases)
  const remove = async () => {
    try {
      await api.lora.adapter(a.id, "remove", { aliases })
    } catch (e) {
      const expected = e instanceof ApiError && e.status === 409 ? (e.data as { aliases?: string[] } | null)?.aliases : undefined
      if (!expected) throw e
      setAliases(expected)
      throw new Error("The aliases that use it have changed. Check them and remove again.")
    }
    onStarted()
  }
  return (
    <Confirm open onOpenChange={(o) => { if (!o) onClose() }} title={`Remove ${a.id}?`} action="Remove adapter" onConfirm={remove}
      description={<>Its files are moved aside, not deleted. {aliases.length
        ? <>{aliases.length === 1 ? "This alias is deleted with it: " : "These aliases are deleted with it: "}<span className="font-medium text-fg [overflow-wrap:anywhere]">{aliases.join(", ")}</span>.</>
        : "No alias uses it."}</>} />
  )
}

function Plate({ a, busy, base, hidden, top, atWork, writing, failed, onWords, onStatus, onUpdate, onStrength, onBits, onRemove, onAct }: {
  a: Adapter; busy: boolean; base: string | null | undefined; hidden: boolean; top: number; atWork: boolean; writing: boolean; failed: string | undefined; onWords(): void; onStatus(status: "testing" | "live"): void; onUpdate(): void; onStrength(): void; onBits(): void; onRemove(): void; onAct(a: Adapter, verb: "load" | "unload"): void
}) {
  const now = useNow(), state = adapterState(a), loaded = a.engine.state === "loaded", repo = a.source.repo, stem = familyStem(base)
  const url = repo ? `https://huggingface.co/${repo}${a.revision.length === 40 ? `/tree/${a.revision}` : ""}` : ""
  const navigate = useNavigate()
  const items: (MenuItem | null)[] = [
    ...(inUse(a) ? [{ label: "Make an alias with it", icon: <IconLayersLinked />, onSelect: () => void navigate(newAliasWith(a.id)) }] : []),
    ...(canLoad(a) ? [{ label: "Load onto the card", icon: <IconDownload />, disabled: busy, onSelect: () => onAct(a, "load") }] : []),
    ...(canUnload(a) ? [{ label: "Unload from the card", icon: <IconPlayerEject />, disabled: busy, onSelect: () => onAct(a, "unload") }] : []),
    ...(a.kind === "lora" ? [{ label: "Edit description…", icon: <IconPencil />, onSelect: onWords }] : []),
    ...(a.kind === "lora" ? [{ label: "Default strength…", icon: <IconAdjustmentsHorizontal />, disabled: busy, onSelect: onStrength }] : []),
    ...(a.bits_choice ? [{ label: "16-bit or 8-bit…", icon: <IconBinary />, onSelect: onBits }] : []),
    ...(url ? [{ label: "Open on Hugging Face", icon: <IconExternalLink />, onSelect: () => { window.open(url, "_blank", "noopener,noreferrer") } }] : []),
    ...(canRemove(a) ? [null, { label: "Remove adapter", icon: <IconTrash />, danger: true, disabled: busy, onSelect: onRemove }] : []),
  ]
  return (
    <li className="flex min-w-0">
      <Panel signal={a.engine.state} light="var(--gpu0)" className="w-full" bodyClassName="flex flex-col gap-3 pt-3">
        <div className="flex items-start gap-x-3 gap-y-1 max-sm:flex-wrap">
          <h2 className="min-w-0 text-lg/6 font-semibold [overflow-wrap:anywhere]">{a.id}{a.bits === 8 ? <Badge className="ml-2 align-text-bottom">8-bit</Badge> : null}</h2>
          <span className="ml-auto flex shrink-0 items-center gap-3 text-sm">
            <Status tone={atWork && loaded ? "ok" : state.tone} live={atWork && loaded}>{atWork && loaded ? "At work now" : state.word}</Status>
            {items.length ? <Menu trigger={<IconButton label={`Actions for ${a.id}`} size="sm" className="-my-1"><IconDots /></IconButton>} items={items} /> : null}
          </span>
        </div>
        <div>
          {a.about ? <Clamp>{a.about}</Clamp> : null}
          {a.loops?.filter((l) => l.loops > 1).map((l) => (
            <p key={l.alias} className="mt-1 text-sm text-pretty text-warn [overflow-wrap:anywhere]">
              {l.alias} repeated itself in {l.loops} of {l.replies} replies and was stopped. {a.kind === "lora" ? <Link to={`/models/aliases/${encodeURIComponent(l.alias)}`} className="rounded-sm underline underline-offset-3 hover:text-fg">Try a lower strength</Link> : null}
            </p>
          ))}
          {writing ? <p role="status" className="text-sm text-fg-3">Writing the description…</p> : failed && !a.about ? <p className="text-sm text-err [overflow-wrap:anywhere]">No description: {failed}</p> : null}
        </div>
        <div className="grid gap-x-8 gap-y-3 sm:grid-cols-2">
          <Sizes a={a} top={top} onBits={onBits} />
          <div className="min-w-0 text-sm">
            <p className="mb-1.5 text-fg-3">{a.aliases.length ? `In ${a.aliases.length} ${a.aliases.length === 1 ? "alias" : "aliases"}` : "No alias"}{a.engine.last_used && !(atWork && loaded) ? <span className="num">, last used {ago(a.engine.last_used, now)}</span> : null}</p>
            {a.aliases.length ? <Sideways row="gap-1">{a.aliases.map((name) => (
              <Link key={name} to={`/models/aliases/${encodeURIComponent(name)}`} title={name} className="inline-flex min-h-7 items-center rounded-sm bg-raised px-2 text-fg-2 [overflow-wrap:anywhere] hover:text-fg">{stem && name.startsWith(stem) ? name.slice(stem.length) : name}</Link>
            ))}</Sideways> : inUse(a) ? <Link to={newAliasWith(a.id)} className="rounded-sm underline underline-offset-3">Make an alias with it</Link> : null}
          </div>
        </div>
        <div className="flex flex-wrap items-center gap-x-4 gap-y-2 border-t border-line pt-3 text-sm text-fg-3">
          {a.kind === "lora" && inUse(a) ? (
            <Segmented<"testing" | "live"> label={`Status of ${a.id}`} value={a.status === "live" ? "live" : "testing"} onChange={(v) => { if (v !== a.status) onStatus(v) }}
              options={[{ value: "testing", label: "Testing" }, { value: "live", label: "Live" }]} />
          ) : null}
          {hasUpdate(a) ? <Button size="sm" disabled={busy} onClick={onUpdate}>{a.update.latest ? `Update to ${shortRev(a.update.latest)}` : "Update"}</Button> : null}
          {hidden ? <Badge tone="warn" title="Its aliases are left out of the model list">Hidden from the list</Badge> : null}
          {a.engine.pinned ? <span>Pinned on the card</span> : null}
          {a.engine.state === "no seat" && inUse(a) ? <span>Takes a seat when used</span> : null}
          {a.update.error ? <span className="text-err [overflow-wrap:anywhere]">{a.update.error}</span> : null}
          {a.bits_error ? <span className="text-err [overflow-wrap:anywhere]">{a.bits_error}</span> : null}
          <span className="num flex min-w-0 flex-wrap gap-x-4">
            {repo ? <a href={url} target="_blank" rel="noopener noreferrer" title={a.revision ? `Commit ${shortRev(a.revision)}` : undefined} className="rounded-sm underline-offset-3 [overflow-wrap:anywhere] hover:text-fg hover:underline">{repo}{a.source.subfolder ? ` / ${a.source.subfolder}` : ""}</a>
              : a.source.type === "trained" && a.source.job ? <Link to={`/models/training/${encodeURIComponent(a.source.job)}`} className="rounded-sm underline-offset-3 hover:text-fg hover:underline">Trained here, version {a.source.version}</Link>
                : <span>Local files</span>}
            {typeof a.strength === "number" ? <span>strength {weightText(a.strength)}</span> : null}
            {a.targets ? <span title={a.targets}>changes {a.changes || targetsSummary(a.targets)}</span> : a.rank ? <span>rank {a.rank}</span> : null}
            {a.license ? <span>licence {a.license}</span> : null}
          </span>
        </div>
      </Panel>
    </li>
  )
}

/** The memory set aside for adapters on card 0, each loaded one with its share. */
function Room({ room, working }: { room: NonNullable<ReturnType<typeof roomOf>>; working: ReadonlySet<string> }) {
  const all = Math.max(room.total, room.total + room.over), used = room.parts.reduce((n, p) => n + p.bytes, 0)
  return (
    <Panel title="Room on card 0" note={room.over ? `${bytes(room.over)} more than the ${bytes(room.total)} set aside, taken from the experts' places` : `${bytes(used)} of ${bytes(room.total)} set aside for adapters, ${bytes(room.free)} free`} signal={room.parts.map((p) => p.id).join()} light="var(--gpu0)">
      <Rows as="ul" label="Loaded adapters by size" className="flex h-13 gap-0.5 bg-raised">
        {room.parts.map((p) => (
          <li key={p.id} title={`${p.id}, ${bytes(p.bytes)}`} style={{ width: `${(p.bytes / all) * 100}%` }} className="grow-in @container relative min-w-1 overflow-hidden bg-gpu0/25 py-1.5 text-sm">
            <i aria-hidden="true" className={cn("absolute inset-x-0 bottom-0 h-1 bg-gpu0", working.has(p.id) && "pulse-dot")} />
            <span className="block px-2.5 @max-[4rem]:hidden"><span className="block truncate font-medium">{p.id}</span><span className="num block truncate text-xs text-fg-2">{bytes(p.bytes)}</span></span>
          </li>
        ))}
      </Rows>
    </Panel>
  )
}

/** The size now and at the other choice as bars: whether changing it is worth it is seen, not computed. */
function Sizes({ a, top, onBits }: { a: Adapter; top: number; onBits(): void }) {
  const size = bitsSizes(a), has = bitsOf(a), one = tableBytes(a) ?? 0, loaded = a.engine.state === "loaded"
  const bar = (label: string, value: number, now: boolean, about = false) => (
    <span className="grid grid-cols-[3.25rem_minmax(0,1fr)_5.5rem] items-center gap-2 py-0.5">
      <span className={now ? "text-fg-2" : "text-fg-3"}>{label}</span>
      <span className="h-2"><i className={cn("grow-in block h-full min-w-0.5", now ? (loaded ? "bg-gpu0" : "bg-fg-3") : "border border-line-strong")} style={{ width: `${(value / top) * 100}%` }} /></span>
      <span className={cn("num text-right", now ? "text-fg" : "text-fg-3")}>{about ? "~" : ""}{bytes(value)}</span>
    </span>
  )
  const title = loaded && a.engine.vram_bytes ? `Loaded: ${bytes(a.engine.vram_bytes)} on both cards` : "Not loaded: takes nothing now"
  return (
    <div className="min-w-0 text-sm" title={title}>
      <p className="mb-1 text-fg-3">Size on card 0{size || !one ? "" : loaded ? "" : ", once it is loaded"}</p>
      {size ? <button type="button" onClick={onBits} aria-label={`16-bit or 8-bit for ${a.id}`} className="w-full rounded-sm text-left hover:bg-hover">{(["16", "8"] as const).map((b) => <span key={b} className="block">{bar(`${b}-bit`, size[b], b === has, b !== has && !size.exact)}</span>)}</button>
        : one ? bar("Now", one, true) : <p>{a.kind === "lora" ? "–" : "Part of the model, takes no table"}</p>}
    </div>
  )
}

function OperationStrip({ op, onClose }: { op: NonNullable<AdaptersData["operation"]>; onClose(): void }) {
  const running = isRunning(op), failed = op.state === "failed"
  return (
    <section aria-live="polite" className={cn("arrive hud hud-solid px-4 py-3", failed ? "border-err/50" : "border-line-strong")}>
      <div className="flex items-center gap-3">
        {running ? <Status tone="read" live className="font-medium">{operationTitle(op)}</Status> : <span className="flex items-center gap-2 font-medium"><Outcome ok={!failed} />{operationTitle(op)}</span>}
        <span className="text-sm text-fg-3">{running ? "Running" : failed ? "Failed" : "Done"}</span>
        {running ? null : <IconButton label="Dismiss" size="sm" className="ml-auto" onClick={onClose}><IconX /></IconButton>}
      </div>
      {running ? <div className="mt-2.5"><Progress value={null} label={operationTitle(op)} className="bg-read" /></div> : null}
      <Rows as="ol" className="mt-2 flex flex-col gap-0.5 text-sm">
        {op.steps.map((step, i) => {
          const current = i === op.steps.length - 1 && op.state !== "done"
          return (
            <li key={i} className={cn("flex items-start gap-2 [overflow-wrap:anywhere]", current ? (failed ? "text-err" : "text-fg") : "text-fg-3")}>
              <span aria-hidden="true" className="mt-0.5 w-4 shrink-0 text-center">{current ? (failed ? <IconX className="size-4" /> : "›") : <IconCheck className="size-4" />}</span>{step}
            </li>
          )
        })}
      </Rows>
      {failed ? <p role="alert" className="mt-2 text-sm text-err [overflow-wrap:anywhere]">{op.error}{op.kind === "update" ? " The old version stays." : op.kind === "convert" ? " The adapter stays as it was." : ""}</p> : null}
    </section>
  )
}

const ADD_FIELDS: [keyof AddFields, string, string][] = [
  ["repo", "Repository", "Hugging Face, owner/name."],
  ["id", "Adapter id", "The short name aliases use."],
  ["strength", "Default strength (optional)", "0 to 4. Empty means 1."],
  ["revision", "Commit (optional)", "Empty takes the newest one and pins it."],
  ["subfolder", "Subfolder (optional)", "Where the adapter files are, if not at the top."],
  ["file", "GGUF file (optional)", "Only for a GGUF adapter."],
  ["alias", "Test alias (optional)", "The hidden alias it is tried on."],
]

function AddSheet({ open, onOpenChange, data, aliases, onStarted }: { open: boolean; onOpenChange(v: boolean): void; data: AdaptersData; aliases: AliasesData | undefined; onStarted(): void }) {
  const [fields, setFields] = useState(NO_ADD), [busy, setBusy] = useState(false), [error, setError] = useState("")
  const errors = addErrors(fields, data.adapters.map((a) => a.id), aliases?.aliases.map((a) => a.name) ?? [])
  const running = isRunning(data.operation)
  const ready = !!fields.repo.trim() && !!fields.id.trim() && !Object.keys(errors).length && !running && !busy
  const submit = async (e: FormEvent) => {
    e.preventDefault()
    if (!ready) return
    setBusy(true); setError("")
    try {
      await api.lora.add(addBody(fields))
      setFields(NO_ADD)
      onOpenChange(false)
      onStarted()
    } catch (x) {
      setError(errorText(x))
    } finally {
      setBusy(false)
    }
  }
  return (
    <Sheet open={open} onOpenChange={(o) => { setError(""); onOpenChange(o) }} title="Add adapter" description="It is downloaded, audited and tried on a hidden alias. What you typed stays here if you close this."
      footer={<><Button onClick={() => onOpenChange(false)}>Cancel</Button><Button variant="primary" type="submit" form="add-adapter" disabled={!ready}>Add adapter</Button></>}>
      <form id="add-adapter" onSubmit={(e) => void submit(e)} className="flex flex-col gap-4">
        {ADD_FIELDS.map(([key, label, hint]) => (
          <Fragment key={key}>
            <Field label={label} hint={hint} error={errors[key]}>
              {(c) => <Input {...c} autoFocus={key === "repo"} autoComplete="off" spellCheck={false} inputMode={key === "strength" ? "decimal" : undefined} className="font-mono text-sm" value={fields[key]} onChange={(e) => setFields({ ...fields, [key]: e.target.value })} />}
            </Field>
            {key === "strength" ? (
              <div className="flex flex-col items-start gap-1.5">
                <span className="text-sm font-medium">Table bits</span>
                <BitsChoice value={fields.bits === "8" ? "8" : "16"} onChange={(bits: Bits) => setFields({ ...fields, bits })} />
                <p className="text-sm text-fg-3">{BITS_SENTENCE}</p>
              </div>
            ) : null}
          </Fragment>
        ))}
        {running ? <p className="text-sm text-warn">Another operation is running. Add when it ends.</p> : null}
        {error ? <ErrorNote>{error}</ErrorNote> : null}
      </form>
    </Sheet>
  )
}
