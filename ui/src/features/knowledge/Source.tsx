/** One source: its pages with what was read of them, and how it is kept current. */
import { useState } from "react"
import { Link, useNavigate, useSearchParams } from "react-router"
import { IconArrowLeft, IconExternalLink, IconRefresh, IconTrash } from "@tabler/icons-react"
import { cn } from "cn"

import { api } from "@/api/client"
import { OrTheList } from "@/app/last"
import { Page } from "@/app/page"
import { Button, IconButton } from "@/components/ui/button"
import { Failure } from "@/components/ui/failure"
import { Field, Input, SearchInput } from "@/components/ui/fields"
import { countOf, escEmpties } from "@/components/ui/find"
import { Select } from "@/components/ui/select"
import { Confirm, Modal, Sheet } from "@/components/ui/overlay"
import { Empty, ErrorNote, Panel, Skeleton } from "@/components/ui/panel"
import { Segmented } from "@/components/ui/segmented"
import { Markdown } from "@/features/models/bits"
import { errorText, isMissing } from "@/features/models/domain"
import { finder } from "@/lib/find"
import { ago, duration, int, tokens } from "@/lib/format"
import { useNow } from "@/lib/useNow"
import { usePoll } from "@/lib/usePoll"
import { askedText, countsText, FlowSheet, sent, useOpenPage, Way } from "@/features/script"
import { AdvisorButton } from "@/features/train/Advisor"
import { OriginNote } from "@/features/train/bits"
import { EdgeBar, SourceState, useDo, useOverview, useSource } from "./bits"
import { FactList } from "./FactList"
import { FilePicker, sendFiles } from "./Files"
import { stepOf } from "./due"
import { Facts, Learning } from "./Learning"
import { Next, Samples } from "./Next"
import { onFor, packFrom } from "./packData"
import { canLookUp, hasPassages, noPack, onlyLookUp } from "./lookUp"
import { PackOf, usePacks } from "./Packs"
import { TrySearch } from "./Search"
import { Part, Uses } from "./Uses"
import { COLUMN_NAMES, count, foundText, intervals, leftOut, nextText, things, wayOf, type Columns, type PageRow, type PageText, type SourceDetail } from "./domain"

const SHOWN = 200       // rows drawn at once; the filter finds the others

const Back = () => <Link to="/knowledge" className="mb-3 inline-flex h-8 items-center gap-1.5 rounded-sm text-sm text-fg-2 hover:text-fg"><IconArrowLeft aria-hidden="true" className="size-4" />All sources</Link>

export function SourcePage({ id }: { id: string }) {
  const feed = useSource(id), overview = useOverview(), navigate = useNavigate(), s = feed.data
  const { run, busy } = useDo(() => { feed.refresh(); overview.refresh() }), [asking, setAsking] = useState<"name" | "delete" | null>(null)
  const [writing, setWriting] = useState<"in" | "facts" | null>(null), packs = usePacks(), found = packFrom(packs.data?.packs, id), pack = found?.[1], [, setSearch] = useSearchParams()
  useOpenPage(s ? { place: { for: "pack", source: s.id, ...(writing === "facts" ? { at: writing } : {}) }, name: `${writing === "facts" ? "the blocks behind the facts of " : ""}the knowledge source ${s.id}`, showScript: () => setWriting((was) => was ?? "in") } : null)
  if (!s) {
    return (
      <Page title="Knowledge source"><Back />
        {isMissing(feed.error) ? <Panel><Empty title="There is no such source"><OrTheList />It may have been deleted.</Empty></Panel>
          : feed.error ? <ErrorNote action={<Button size="sm" onClick={feed.refresh}>Try again</Button>}>Could not load the source: {errorText(feed.error)}</ErrorNote> : <Skeleton className="h-96" />}
      </Page>
    )
  }
  const taught = Object.keys(overview.data?.languages ?? {}).length > 0, step = stepOf(s, pack), looks = canLookUp(s), trains = !onlyLookUp(s) && !noPack(s)
  return (
    <Page title={s.name} note={<SourceState source={s} />} actions={
      <>
        <Button variant="ghost" onClick={() => setAsking("delete")}>Delete source</Button>
        <Button variant="ghost" onClick={() => setAsking("name")}>Rename</Button>
        {taught && trains ? <AdvisorButton of="source" id={s.id} name={s.name} /> : null}
        {s.kind === "upload" ? null : s.state === "idle" ? <Button disabled={busy} onClick={() => void run("check it", () => api.knowledge.act(s.id, "check"))}><IconRefresh />Check now</Button>
          : <Button disabled={busy} onClick={() => void run("stop it", () => api.knowledge.act(s.id, "stop"))}>Stop reading</Button>}
      </>
    }>
      <Back />
      {looks ? <Uses source={s} refresh={feed.refresh} packs={packs.data} found={found} run={run} way={<Way label="The way to a pack" stages={wayOf(s, pack && onFor(pack), setWriting)} />} />
        : <Way label="From the source to its use" stages={wayOf(s, pack && onFor(pack), setWriting)} />}
      <div className="grid gap-4 xl:grid-cols-[minmax(0,1fr)_minmax(18rem,22rem)]">
        <div className="flex min-w-0 flex-col gap-4">
          {hasPassages(s) ? <TrySearch source={s} /> : null}
          {taught && (trains || step === "read" || step === "empty") ? <Part id="next"><Next source={s} overview={overview.data!} step={step} pack={found} run={run} busy={busy} /></Part> : null}
          {trains ? <Part id="facts"><FactList source={s} run={run} /></Part> : null}
          {taught && trains ? <Part id="learning"><Learning source={s} overview={overview.data!} step={step} run={run} change={() => setWriting("facts")} /></Part> : null}
          <Samples source={s} showAll={() => { const first = s.page_list[0]; if (first) setSearch({ page: first.key }) }} />
          <Pages source={s} run={run} />
        </div>
        <div className="flex min-w-0 flex-col gap-4">
          <Part id="source"><Current source={s} run={run} change={() => setWriting("in")} /></Part>
          {s.kind === "upload" ? <MoreFiles source={s} accepted={overview.data?.files ?? []} refresh={feed.refresh} /> : null}
          {pack && !looks ? <Part id="pack"><PackOf source={s.id} /></Part> : null}
          <Versions source={s} />
        </div>
      </div>
      {writing === "in" ? <FlowSheet place={{ for: "pack", source: s.id }} rows={s.prepared?.in ?? (s.dataset ? s.dataset.rows : s.pages)} action="Save and prepare" onClose={() => setWriting(null)}
        use={async (script) => { await api.knowledge.act(s.id, "edit", { script: script && sent(script) }); await run("show it", async () => undefined, script ? "The pages are being prepared" : "The blocks are out of use") }} /> : null}
      {writing === "facts" ? <FlowSheet place={{ for: "pack", at: "facts", source: s.id }} rows={s.learnt?.found} action="Use at the next writing" onClose={() => setWriting(null)}
        use={async (script) => { await api.knowledge.act(s.id, "edit", { fact_script: script && sent(script) }); await run("show it", async () => undefined, "Write the learning text again and they work") }} /> : null}
      {asking === "name" ? <Rename source={s} onClose={() => setAsking(null)} save={(name) => run("rename it", () => api.knowledge.act(s.id, "edit", { name }), `Renamed to ${name}`)} /> : null}
      <Confirm open={asking === "delete"} onOpenChange={(o) => setAsking(o ? "delete" : null)} title={`Delete ${s.name}?`} action="Delete source"
        description={`Its ${count(s.pages, things(s))} and all versions are removed from this server.`}
        onConfirm={async () => { await api.knowledge.act(s.id, "delete"); overview.refresh(); void navigate("/knowledge") }} />
    </Page>
  )
}

type Run = ReturnType<typeof useDo>["run"]

function Current({ source: s, run, change }: { source: SourceDetail; run: Run; change(): void }) {
  const made = s.prepared, waits = (made?.sha ?? "") !== (s.script?.sha ?? ""), next = nextText(s, useNow(10))
  const facts: [string, React.ReactNode][] = [
    ...(s.link ? [["Link", <a href={s.link} target="_blank" rel="noopener noreferrer" className="underline underline-offset-3 [overflow-wrap:anywhere]">{s.link}</a>] as [string, React.ReactNode]] : []),
    ["Holds", <span className="num">{count(s.pages, things(s))}, {tokens(s.chars)} characters</span>],
    ...(s.how && s.link ? [["Found by", s.how] as [string, React.ReactNode]] : []),
    ...(s.dataset ? [["Part", `${s.dataset.config}, ${s.dataset.split}, at most ${count(s.dataset.rows, "row")}`],
      ["Columns", Object.entries(s.dataset.columns ?? {}).map(([k, v]) => `${COLUMN_NAMES[k as keyof Columns].toLowerCase()}: ${v}`).join(", ") || (s.script ? "All, for the blocks" : "Not read yet")]] as [string, React.ReactNode][] : []),
    ...(s.commit ? [["Commit", <code className="font-mono text-sm">{s.commit.slice(0, 8)}</code>] as [string, React.ReactNode]] : []),
    ["Licence", s.licence ?? "Not stated"],
    ...(s.script || made ? [["Blocks", <span className="num">{waits ? s.script ? "New, not run yet" : "Taken away, not read again yet" : [countsText(made!), askedText(made!.asked)].filter(Boolean).join(", ")}</span>] as [string, React.ReactNode]] : []),
  ]
  return (
    <Panel title={s.kind === "upload" ? "About this source" : "Kept current"} actions={s.progress ? <span className="num text-sm text-read">{s.progress.total ? `${int(s.progress.done)} of ${count(s.progress.total, s.dataset ? "row" : things(s))}` : "Looking for its pages"}</span> : null}>
      <EdgeBar source={s} making={null} className="top-0" />
      {s.last && !s.last.ok ? <p role="alert" className={cn("mb-3 text-sm [overflow-wrap:anywhere]", s.pages ? "text-warn" : "text-err")}><Failure {...s.last} />.{s.pages ? " What was read before is kept." : ""}</p> : null}
      {s.note ? <p className="mb-3 text-sm text-pretty text-warn">{s.note}.</p> : null}
      <dl className="grid grid-cols-[auto_minmax(0,1fr)] gap-x-4 gap-y-2 text-sm">
        {facts.map(([k, v]) => <div key={k} className="contents"><dt className="text-fg-3">{k}</dt><dd className="min-w-0">{v}</dd></div>)}
      </dl>
      {s.dataset ? <div className="mt-3"><OriginNote origin={made?.origin ?? s.dataset.origin} /></div> : null}
      {s.dataset?.read ? <p className="num mt-2 text-sm text-pretty text-fg-3">{int(s.dataset.kept ?? 0)} of {count(s.dataset.read, "row")} read were taken.{leftOut(s.dataset) ? ` Left out: ${leftOut(s.dataset)}.` : ""}</p> : null}
      {made?.failed && !waits ? <p className="mt-2 text-sm text-warn [overflow-wrap:anywhere]">Row {int(made.errors[0].row)} failed: {made.errors[0].error}</p> : null}
      {made && !s.dataset && leftOut(made) ? <p className="num mt-2 text-sm text-pretty text-fg-3">Left out: {leftOut(made)}.</p> : null}
      {s.pages || s.script ? <Button size="sm" className="mt-3" onClick={change}>{s.script ? "Change the blocks" : "Prepare with blocks"}</Button> : null}
      {s.kind !== "upload" ? (
        <Field label="Read it again" className="mt-4" hint={next ? next[0].toUpperCase() + next.slice(1) : undefined}>
          {(c) => <Select {...c} className="min-w-56 self-start" value={String(s.every_h)} onChange={(h) => void run("change it", () => api.knowledge.act(s.id, "edit", { every_h: Number(h) }))} options={intervals(s.every_h).map((i) => ({ value: String(i.h), title: i.label[0].toUpperCase() + i.label.slice(1), about: i.h ? undefined : "It stays as it is until you press the button." }))} />}
        </Field>
      ) : null}
    </Panel>
  )
}

function MoreFiles({ source, accepted, refresh }: { source: SourceDetail; accepted: string[]; refresh(): void }) {
  const [busy, setBusy] = useState(false)
  const send = async (files: File[]) => { setBusy(true); await sendFiles(source.id, files); setBusy(false); refresh() }
  return <Panel title="Add files" note="The same name replaces the older file"><FilePicker accepted={accepted} files={[]} disabled={busy} onChange={(f) => void send(f)} /></Panel>
}

function Versions({ source: s }: { source: SourceDetail }) {
  const fails = s.checks.filter((c) => !c.ok).length, now = useNow(10)
  return (
    <Panel title="Changes" note="Each time something changed">
      {s.versions.length ? (
        <ol aria-label="Versions" className="divide-y divide-line text-sm">
          {s.versions.map((v) => <li key={v.v} className="num flex flex-wrap justify-between gap-x-3 py-1.5"><span>Version {v.v}: {foundText(v)}</span><span className="text-fg-3">{ago(v.at, now)}</span></li>)}
        </ol>
      ) : <p className="text-sm text-fg-3">Nothing has been read yet.</p>}
      {s.checks.length && s.kind !== "upload" ? (
        <p className="num mt-2 border-t border-line pt-2 text-sm text-fg-3">
          {count(s.checks.length, "check")} so far, {fails ? `${int(fails)} failed` : "none failed"}{s.last?.seconds != null ? `. The last one took ${duration(s.last.seconds)}` : ""}.
        </p>
      ) : null}
    </Panel>
  )
}

function Pages({ source: s, run }: { source: SourceDetail; run: Run }) {
  const [find, setFind] = useState(""), [search, setSearch] = useSearchParams(), open = s.page_list.find((p) => p.key === search.get("page"))
  const hit = finder(find), hits = s.page_list.filter((p) => hit([p.title, p.key]))
  const show = (key: string | null) => setSearch(key ? { page: key } : {}, { replace: !key })
  const unread = s.page_list.filter((p) => p.error).length
  // the one page of a dataset of facts is its table: its first rows are shown above
  const only = !!s.sample?.length && s.page_list.length === 1, reader = open?.sha ? <Reader id={s.id} page={open} onClose={() => show(null)} /> : null
  if (only) return reader
  return (
    <Panel title={s.kind === "upload" ? "Files" : s.dataset ? "What was read" : "Pages"} note={unread ? `${count(unread, things(s))} could not be read last time` : undefined}
      actions={s.page_list.length > 10 ? <SearchInput label="Filter pages" count={countOf(!!find.trim(), hits.length, s.page_list.length)} className="w-60" value={find} onChange={(e) => setFind(e.target.value)} onKeyDown={escEmpties(find, () => setFind(""))} /> : null}>
      {hits.length ? (
        <ul aria-label={s.kind === "upload" ? "Files" : "Pages"} className="divide-y divide-line">
          {hits.slice(0, SHOWN).map((p) => (
            <li key={p.key} className="flex items-center gap-2 py-1.5">
              <button type="button" disabled={!p.sha} onClick={() => show(p.key)} className="min-w-0 flex-1 rounded-sm text-left enabled:hover:underline enabled:hover:underline-offset-3">
                <span className="block [overflow-wrap:anywhere]">{p.title || p.key}</span>
                {p.error ? <span className="block text-sm text-warn">{p.error}{p.sha ? "; its last text is kept" : ""}</span> : null}
              </button>
              <span className="num text-sm text-fg-3">{p.chars != null ? tokens(p.chars) : ""}</span>
              {s.kind === "upload" ? <IconButton label={`Remove ${p.key}`} size="sm" onClick={() => void run("remove it", () => api.knowledge.act(s.id, "remove", { file: p.key }), `Removed ${p.key}`)}><IconTrash /></IconButton> : null}
            </li>
          ))}
        </ul>
      ) : <Empty title={find.trim() ? "No page matches" : s.kind === "upload" ? "No files yet" : "No pages yet"} className="py-6">{find.trim() ? "The filter looks at titles and addresses." : s.state === "idle" ? undefined : "They appear here while the source is read."}</Empty>}
      {hits.length > SHOWN ? <p className="num mt-2 text-sm text-fg-3">The first {SHOWN} of {int(hits.length)}. Filter to find the others.</p> : null}
      {reader}
    </Panel>
  )
}

/** What was read of a page: what the model would learn from, not the page as its site draws it. */
function Reader({ id, page, onClose }: { id: string; page: PageRow; onClose(): void }) {
  const got = usePoll(`knowledge-page-${id}`, async () => (await api.knowledge.page(id, page.sha!)) as PageText, { key: page.sha!, intervalMs: 3_600_000 })
  const [search, setSearch] = useSearchParams(), view = search.get("show") === "facts" ? "facts" : "page", facts = got.data?.facts ?? [], now = useNow(10)
  return (
    <Sheet open onOpenChange={(o) => { if (!o) onClose() }} title={page.title || page.key} description={`As it was read${page.fetched ? ` ${ago(page.fetched, now)}` : ""}`} size="medium">
      {page.url ? <p className="mb-3 text-sm"><a href={page.url} target="_blank" rel="noopener noreferrer" className="inline-flex items-center gap-1 text-fg-2 underline underline-offset-3 [overflow-wrap:anywhere]">{page.url}<IconExternalLink aria-hidden="true" className="size-4 shrink-0" /></a></p> : null}
      {facts.length ? <Segmented<"page" | "facts"> label="What to show" className="mb-3" value={view} onChange={(v) => setSearch((p) => { if (v === "facts") p.set("show", v); else p.delete("show"); return p }, { replace: true })} options={[{ value: "page", label: "Page" }, { value: "facts", label: "Facts", count: facts.length }]} /> : null}
      {got.data ? view === "facts" && facts.length ? <Facts page={got.data} /> : <Markdown text={got.data.text} /> : got.error ? <ErrorNote>{errorText(got.error)}</ErrorNote> : <Skeleton className="h-96" />}
    </Sheet>
  )
}

function Rename({ source, onClose, save }: { source: SourceDetail; onClose(): void; save(name: string): Promise<boolean> }) {
  const [name, setName] = useState(source.name)
  return (
    <Modal open onOpenChange={(o) => { if (!o) onClose() }} title="Rename source" footer={<><Button onClick={onClose}>Cancel</Button><Button type="submit" form="rename-source" variant="primary" disabled={!name.trim()}>Save name</Button></>}>
      <form id="rename-source" onSubmit={(e) => { e.preventDefault(); if (name.trim()) void save(name.trim()).then((ok) => { if (ok) onClose() }) }}>
        <Field label="Name">{(c) => <Input {...c} maxLength={80} value={name} onChange={(e) => setName(e.target.value)} />}</Field>
      </form>
    </Modal>
  )
}
