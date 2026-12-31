/** The packs of this server and what each does on an alias: on or off, and how strongly. */
import { useEffect, useState } from "react"
import { Link, useSearchParams } from "react-router"

import { api } from "@/api/client"
import { Badge, Status } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Field, Input, Switch } from "@/components/ui/fields"
import type { Find } from "@/components/ui/find"
import { Select } from "@/components/ui/select"
import { Confirm, Modal, Sheet } from "@/components/ui/overlay"
import { ErrorNote, Panel } from "@/components/ui/panel"
import { errorText, isMissing, type AliasRow } from "@/features/models/domain"
import { Strength } from "@/features/models/Strength"
import { Beside } from "@/features/train/Beside"
import { bytes, int } from "@/lib/format"
import { usePoll } from "@/lib/usePoll"
import { Names, useDo } from "./bits"
import { count, type SourceDetail } from "./domain"
import { changed, hitText, learntText, MAX_STRENGTH, missedOf, onFor, originText, packName, rowsOf, sharedText, testLines, usual, type AliasPack, type Pack, type PacksData, type Shared, packFrom } from "./packData"

let loading = false
export const usePacks = () => usePoll("knowledge-packs", async () => {
  const got = (await api.packs.list()) as PacksData
  loading = got.operation?.state === "running" || Object.values(got.packs).some((p) => p.state === "loading")
  return got
}, { intervalMs: () => (loading ? 1500 : 10_000) })

export const packHit = (find: Find, id: string, p: Pack) => find.hit([p.name, id, p.about, originText(p), ...onFor(p)])

/** Nothing on a server whose engine cannot take packs. */
export function Packs({ find }: { find: Find }) {
  const feed = usePacks(), { data } = feed, [search, setSearch] = useSearchParams(), [importing, setImporting] = useState(false)
  const names = usePoll("models-aliases", async () => (await api.lora.aliases()) as unknown as { aliases: AliasRow[] }, { intervalMs: 10_000 })
  if (isMissing(feed.error) || (!data && !feed.error)) return null
  if (!data) return <ErrorNote action={<Button size="sm" onClick={feed.refresh}>Try again</Button>}>Could not load the packs: {errorText(feed.error)}</ErrorNote>
  const aliases = [...new Set([...(names.data?.aliases ?? []).map((a) => a.name), ...Object.keys(data.aliases)])]
  const picked = search.get("alias") ?? "", alias = aliases.includes(picked) ? picked : Object.keys(data.aliases).find((a) => data.aliases[a].length) ?? aliases[0]
  const go = (key: "alias" | "pack", value: string | null) => { const next = new URLSearchParams(search); if (value) next.set(key, value); else next.delete(key); setSearch(next, { replace: key === "alias" }) }
  const ids = Object.keys(data.packs), shown = search.get("pack")
  return (
    <Panel title="Packs" note="What a source taught the model, switched on per alias" actions={<>
      {ids.length && alias ? <Select aria-label="Alias" className="max-w-56" value={alias} onChange={(a) => go("alias", a)} options={aliases.map((a) => ({ value: a, title: a, about: names.data?.aliases.find((x) => x.name === a)?.purpose || undefined }))} /> : null}
      <Button size="sm" onClick={() => setImporting(true)}>Import pack</Button>
    </>}>
      {data.operation?.state === "running" ? <Status tone="read" live className="mb-2">Importing a pack</Status> : null}
      {data.operation?.state === "failed" ? <p role="alert" className="mb-2 text-sm text-err [overflow-wrap:anywhere]">The import failed: {data.operation.error}</p> : null}
      {ids.length && alias ? <OnAlias key={alias} find={find} alias={alias} data={data} refresh={feed.refresh} onOpen={(id) => go("pack", id)} />
        : <p className="text-sm text-fg-3">No packs yet. A pack is trained from a source, or imported from Hugging Face.</p>}
      {ids.length ? <p className="mt-2 text-sm text-pretty text-fg-3">A pack is woken by names: it answers best when the question names the thing it is about. Open a pack to see its names.</p> : null}
      <Beside />
      {shown && data.packs[shown] ? <PackSheet id={shown} pack={data.packs[shown]} refresh={feed.refresh} onClose={() => go("pack", null)} /> : null}
      {importing ? <ImportDialog onClose={() => setImporting(false)} refresh={feed.refresh} /> : null}
    </Panel>
  )
}

function OnAlias({ find, alias, data, refresh, onOpen }: { find: Find; alias: string; data: PacksData; refresh(): void; onOpen(id: string): void }) {
  const { run, busy } = useDo(refresh), rows = rowsOf(data, alias), on = rows.filter((p) => p.on && p.strength > 0)
  const set = (id: string, to: { on?: boolean; strength?: number }) => run("change the packs", () => api.packs.setAlias(alias, changed(data, alias, id, to)))
  return (
    <>
      <ul aria-label={`Packs on ${alias}`} className="divide-y divide-line">
        <li className="flex flex-wrap items-baseline gap-x-3 py-2.5"><span className="font-medium">Stock table</span><span className="num text-sm text-fg-3">always on, strength 1</span></li>
        {rows.filter((p) => packHit(find, p.id, data.packs[p.id])).map((p) => <Row key={p.id} id={p.id} pack={data.packs[p.id]} place={p} busy={busy} set={(to) => set(p.id, to)} onOpen={() => onOpen(p.id)} />)}
      </ul>
      {on.length > 1 ? <SharedRows alias={alias} on={on} data={data} /> : null}
    </>
  )
}

function Row({ id, pack, place, busy, set, onOpen }: { id: string; pack: Pack; place: Required<AliasPack>; busy: boolean; set(to: { on?: boolean; strength?: number }): Promise<boolean>; onOpen(): void }) {
  const [value, setValue] = useState(place.strength), name = pack.name || id
  useEffect(() => setValue(place.strength), [place.strength])
  const save = (v: number) => { if (v !== place.strength) void set({ strength: v }).then((ok) => { if (!ok) setValue(place.strength) }) }
  return (
    <li className="py-2.5">
      <div className="flex items-center gap-3">
        <Switch label={`${name} on this alias`} checked={place.on} disabled={busy || pack.state === "failed"} onCheckedChange={(on) => void set({ on })} />
        <div className="min-w-0 flex-1">
          <p className="flex flex-wrap items-baseline gap-x-2">
            <button type="button" onClick={onOpen} className="rounded-sm text-left font-medium underline-offset-3 [overflow-wrap:anywhere] hover:underline">{name}</button>
            {pack.status === "testing" ? <Badge>Testing</Badge> : null}
            {pack.state === "loading" ? <Status tone="read" live>Loading</Status> : pack.state === "failed" ? <Status tone="err">Could not be loaded</Status> : null}
          </p>
          <p className="num text-sm text-fg-3" title="Rows of this pack among all rows the requests of its aliases read">Version {pack.version}, {count(pack.rows, "row")}, hit {hitText(pack)}</p>
        </div>
      </div>
      {place.on ? <Strength id={name} value={value} usual={usual(pack)} max={MAX_STRENGTH} onChange={setValue} onCommit={save} className="mt-1 pl-12" /> : null}
    </li>
  )
}

/** The names a pack trained here was taught, while its source still has that text: all of them wake it, as the training keeps every change. */
function Woken({ source, version, missed }: { source: string; version?: number; missed: string[] }) {
  const got = usePoll(`knowledge-names-${source}`, async () => (await api.knowledge.source(source)) as SourceDetail, { intervalMs: 60_000 })
  return got.data?.learnt?.v === version ? <Names names={got.data?.names?.map((n) => (missed.includes(n) ? `${n} (not memorised)` : n))} /> : null
}

function SharedRows({ alias, on, data }: { alias: string; on: Required<AliasPack>[]; data: PacksData }) {
  const key = `${alias} ${on.map((p) => `${p.id}@${data.packs[p.id].digest}:${p.strength}`).join(",")}`
  const got = usePoll("knowledge-shared", async () => (await api.packs.shared(alias)) as Shared, { key, intervalMs: 60_000 })
  if (!got.data?.pairs.length) return null
  return (
    <ul aria-label="Rows that packs share" className="num mt-1 border-t border-line pt-2 text-sm text-pretty text-fg-2">
      {got.data.pairs.map((p) => <li key={`${p.a} ${p.b}`}>{sharedText(p, data.packs)}.</li>)}
    </ul>
  )
}

function PackSheet({ id, pack, refresh, onClose }: { id: string; pack: Pack; refresh(): void; onClose(): void }) {
  const { run, busy } = useDo(refresh), name = pack.name || id, [value, setValue] = useState(usual(pack)), [asking, setAsking] = useState(false), used = onFor(pack)
  const facts: [string, string][] = [["Comes from", originText(pack)], ["Licence", pack.licence || "Not stated"], ["Holds", `${count(pack.rows, "row")}, ${bytes(pack.bytes)}${pack.facts ? `, from ${count(pack.facts, "fact")}` : ""}`],
    ...(pack.languages?.length ? [["Languages", pack.languages.join(", ")] as [string, string]] : []), ["On for", used.join(", ") || "No alias"]]
  return (
    <Sheet open onOpenChange={(o) => { if (!o) onClose() }} title={name} description={pack.about || undefined}
      footer={<Button variant="ghost" disabled={busy || used.length > 0} title={used.length ? "Switch it off on every alias first" : undefined} onClick={() => setAsking(true)}>Remove pack</Button>}>
      <dl className="grid grid-cols-[auto_minmax(0,1fr)] gap-x-4 gap-y-2 text-sm">{facts.map(([k, v]) => <div key={k} className="contents"><dt className="text-fg-3">{k}</dt><dd className="min-w-0 [overflow-wrap:anywhere]">{v}</dd></div>)}</dl>
      {pack.table_checked === false ? <p className="mt-3 text-sm text-warn">This file was not made for this exact model file, or does not say which one it was made for.</p> : null}
      {pack.origin?.source ? <p className="mt-3 text-sm"><Link to={`/knowledge/${encodeURIComponent(pack.origin.source)}`} className="underline underline-offset-3">Its source</Link></p> : null}
      <h3 className="mt-5 mb-1 font-semibold">How to ask</h3>
      <p className="text-sm text-pretty text-fg-2">Name the thing in the question, as its documentation writes it. Without the name the pack is often not found.</p>
      {pack.origin?.source ? <Woken source={pack.origin.source} version={pack.origin.version} missed={missedOf(pack.tests)} /> : null}
      <h3 className="mt-5 mb-1 font-semibold">Status</h3>
      <p className="flex items-center gap-3 text-sm"><span className="min-w-0 flex-1 text-fg-2">{pack.status === "live" ? "Live: you have accepted it." : "Testing: it works, you have not accepted it yet."}</span>
        <Button size="sm" disabled={busy} onClick={() => { const to = pack.status === "live" ? "testing" : "live"; void run("change the status", () => api.packs.edit(id, { status: to }), `${name} is now ${to}`) }}>{pack.status === "live" ? "Mark testing" : "Mark live"}</Button></p>
      <h3 className="mt-5 mb-1 font-semibold">Default strength</h3>
      <Strength id={name} value={value} usual={1} max={MAX_STRENGTH} onChange={setValue} onCommit={(v) => { if (v !== usual(pack)) void run("save the strength", () => api.packs.edit(id, { strength: v })).then((ok) => { if (!ok) setValue(usual(pack)) }) }} />
      <p className="mt-1 text-sm text-fg-3">For every alias that sets none of its own.</p>
      <h3 className="mt-5 mb-1 font-semibold">Test of version {pack.version}</h3>
      {testLines(pack.tests).length ? <ul className="num text-sm text-fg-2">{testLines(pack.tests).map((t) => <li key={t} className="[overflow-wrap:anywhere]">{t}</li>)}</ul> : <p className="text-sm text-fg-3">No test came with it.</p>}
      <h3 className="mt-5 mb-1 font-semibold">Versions</h3>
      <ul aria-label="Pack versions" className="divide-y divide-line">
        {(pack.versions ?? []).map((v) => (
          <li key={v.version} className="flex items-center gap-3 py-1.5"><span className="num min-w-0 flex-1">Version {v.version} <span className="text-sm text-fg-3">{int(v.rows)} rows{learntText(v.tests) ? `, ${learntText(v.tests)}` : ""}</span></span>
            {v.version === pack.version ? <span className="text-sm text-fg-3">In use</span> : <Button size="sm" disabled={busy} onClick={() => void run("change the version", () => api.packs.version(id, v.version), `${name} now uses version ${v.version}`)}>Use version {v.version}</Button>}</li>
        ))}
      </ul>
      <Confirm open={asking} onOpenChange={setAsking} title={`Remove ${name}?`} action="Remove pack" description="All its versions are removed from this server. Its source stays."
        onConfirm={async () => { await api.packs.remove(id); refresh(); onClose() }} />
    </Sheet>
  )
}

function ImportDialog({ onClose, refresh }: { onClose(): void; refresh(): void }) {
  const [link, setLink] = useState(""), [name, setName] = useState(""), { run, busy } = useDo(refresh)
  const submit = async () => { if (await run("import it", () => api.packs.add({ link: link.trim(), ...(name.trim() ? { name: name.trim() } : {}) }), "Import started")) onClose() }
  return (
    <Modal open onOpenChange={(o) => { if (!o) onClose() }} title="Import pack" description="From Hugging Face. Only a file made for this model's own table is accepted; it is checked before it is stored, and it is on for no alias."
      footer={<><Button onClick={onClose}>Cancel</Button><Button type="submit" form="import-pack" variant="primary" disabled={busy || !link.trim()}>Import pack</Button></>}>
      <form id="import-pack" className="flex flex-col gap-4" onSubmit={(e) => { e.preventDefault(); if (link.trim() && !busy) void submit() }}>
        <Field label="Link" hint="The link of a .plepatch or .pleo file, or of its repository.">{(c) => <Input {...c} type="url" autoFocus spellCheck={false} placeholder="https://huggingface.co/owner/name" value={link} onChange={(e) => setLink(e.target.value)} />}</Field>
        <Field label="Name (optional)">{(c) => <Input {...c} maxLength={80} value={name} onChange={(e) => setName(e.target.value)} />}</Field>
      </form>
    </Modal>
  )
}

export const ShowPack = ({ id }: { id: string }) => <Link to={`/knowledge?pack=${encodeURIComponent(id)}`} className="text-sm underline underline-offset-3">Show pack</Link>

/** On a source's page: the pack that was made from it. */
export function PackOf({ source }: { source: string }) {
  const { data } = usePacks(), found = packFrom(data?.packs, source)
  return data && found ? <Panel title="Pack" actions={<ShowPack id={found[0]} />}><PackLines found={found} data={data} /></Panel> : null
}
export function PackLines({ found: [id, pack], data }: { found: [string, Pack]; data: PacksData }) {
  const last = pack.versions?.at(-1), newer = last && last.version !== pack.version ? last : null
  return (
    <>
      <p className="num text-sm text-pretty">Version {pack.version} is in use{pack.origin?.version ? `, made from version ${pack.origin.version} of this source` : ""}. {onFor(pack).length ? `On for ${onFor(pack).join(", ")}.` : `${packName(data.packs, id)} is on for no alias.`}</p>
      {newer ? <p className="mt-1 text-sm text-pretty">Version {newer.version} is ready, not in use yet: take it under Show pack.</p> : null}
    </>
  )
}
