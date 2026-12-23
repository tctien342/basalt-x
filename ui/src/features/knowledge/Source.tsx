/** One source: its pages with what was read of them, and how it is kept current. */
import { useState } from "react"
import { Link, useNavigate, useSearchParams } from "react-router"
import { IconArrowLeft, IconExternalLink, IconRefresh, IconTrash } from "@tabler/icons-react"
import { cn } from "cn"

import { api } from "@/api/client"
import { Page } from "@/app/page"
import { Button, IconButton } from "@/components/ui/button"
import { Failure } from "@/components/ui/failure"
import { Field, Input, SearchInput, Select } from "@/components/ui/fields"
import { Meter } from "@/components/ui/meter"
import { Confirm, Modal, Sheet } from "@/components/ui/overlay"
import { Empty, ErrorNote, Panel, Skeleton } from "@/components/ui/panel"
import { Segmented } from "@/components/ui/segmented"
import { Markdown } from "@/features/models/bits"
import { errorText, isMissing } from "@/features/models/domain"
import { ago, duration, int, tokens } from "@/lib/format"
import { usePoll } from "@/lib/usePoll"
import { askedText, countsText, FlowSheet, sent, useOpenPage, Way } from "@/features/script"
import { OriginNote } from "@/features/train/bits"
import { SourceState, useDo, useOverview, useSource } from "./bits"
import { FactList } from "./FactList"
import { FilePicker, sendFiles } from "./Files"
import { Facts, Learning } from "./Learning"
import { onFor, packFrom } from "./packData"
import { PackOf, usePacks } from "./Packs"
import { COLUMN_NAMES, count, foundText, intervals, leftOut, nextText, things, wayOf, type Columns, type PageRow, type PageText, type SourceDetail } from "./domain"

const SHOWN = 200       // rows drawn at once; the filter finds the others

const Back = () => <Link to="/models/knowledge" className="mb-3 inline-flex h-8 items-center gap-1.5 rounded-sm text-sm text-fg-2 hover:text-fg"><IconArrowLeft aria-hidden="true" className="size-4" />All sources</Link>

export function SourcePage({ id }: { id: string }) {
  const feed = useSource(id), overview = useOverview(), navigate = useNavigate(), s = feed.data
  const { run, busy } = useDo(() => { feed.refresh(); overview.refresh() }), [asking, setAsking] = useState<"name" | "delete" | null>(null)
  const [writing, setWriting] = useState(false), packs = usePacks(), pack = packFrom(packs.data?.packs, id)?.[1]
  if (!s) {
    return (
      <Page title="Knowledge source"><Back />
        {isMissing(feed.error) ? <Panel><Empty title="There is no such source">It may have been deleted.</Empty></Panel>
          : feed.error ? <ErrorNote action={<Button size="sm" onClick={feed.refresh}>Try again</Button>}>Could not load the source: {errorText(feed.error)}</ErrorNote> : <Skeleton className="h-96" />}
      </Page>
    )
  }
  return (
    <Page title={s.name} note={<SourceState source={s} />} actions={
      <>
        <Button variant="ghost" onClick={() => setAsking("delete")}>Delete source</Button>
        <Button variant="ghost" onClick={() => setAsking("name")}>Rename</Button>
        {s.kind === "upload" ? null : s.state === "idle" ? <Button variant="primary" disabled={busy} onClick={() => void run("check it", () => api.knowledge.act(s.id, "check"))}><IconRefresh />Check now</Button>
          : <Button disabled={busy} onClick={() => void run("stop it", () => api.knowledge.act(s.id, "stop"))}>Stop reading</Button>}
      </>
    }>
      <Back />
      <Way label="From the source to its use" stages={wayOf(s, pack && onFor(pack), () => setWriting(true))} />
      <div className="grid gap-4 xl:grid-cols-[minmax(0,1fr)_minmax(20rem,24rem)]">
        <div className="flex min-w-0 flex-col gap-4"><Pages source={s} run={run} /><FactList source={s} run={run} /></div>
        <div className="flex min-w-0 flex-col gap-4 max-xl:order-first">
          <div id="source" tabIndex={-1} className="scroll-mt-4 outline-none"><Current source={s} run={run} writing={writing} setWriting={setWriting} /></div>
          {s.kind === "upload" ? <MoreFiles source={s} accepted={overview.data?.files ?? []} refresh={feed.refresh} /> : null}
          {Object.keys(overview.data?.languages ?? {}).length ? <div id="learning" tabIndex={-1} className="scroll-mt-4 outline-none"><Learning source={s} overview={overview.data!} run={run} /></div> : null}
          {pack ? <div id="pack" tabIndex={-1} className="scroll-mt-4 outline-none"><PackOf source={s.id} /></div> : null}
          <Versions source={s} />
        </div>
      </div>
      {asking === "name" ? <Rename source={s} onClose={() => setAsking(null)} save={(name) => run("rename it", () => api.knowledge.act(s.id, "edit", { name }), `Renamed to ${name}`)} /> : null}
      <Confirm open={asking === "delete"} onOpenChange={(o) => setAsking(o ? "delete" : null)} title={`Delete ${s.name}?`} action="Delete source"
        description={`Its ${count(s.pages, things(s))} and all versions are removed from this server.`}
        onConfirm={async () => { await api.knowledge.act(s.id, "delete"); overview.refresh(); void navigate("/models/knowledge") }} />
    </Page>
  )
}

type Run = ReturnType<typeof useDo>["run"]

function Current({ source: s, run, writing, setWriting }: { source: SourceDetail; run: Run; writing: boolean; setWriting(on: boolean): void }) {
  const made = s.prepared, waits = (made?.sha ?? "") !== (s.script?.sha ?? "")
  useOpenPage({ place: { for: "pack", source: s.id }, name: `the knowledge source ${s.id}`, showScript: () => setWriting(true) })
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
    <Panel title={s.kind === "upload" ? "Files" : "Kept current"}>
      {s.progress ? <div className="mb-3"><Meter total={s.progress.total || 1} label={`Read ${int(s.progress.done)} of ${int(s.progress.total)} ${s.dataset ? "rows" : "pages"}`} parts={[{ label: "Read", value: s.progress.done, className: "bg-read" }]} /></div> : null}
      {s.last && !s.last.ok ? <p role="alert" className={cn("mb-3 text-sm [overflow-wrap:anywhere]", s.pages ? "text-warn" : "text-err")}><Failure {...s.last} />.{s.pages ? " What was read before is kept." : ""}</p> : null}
      {s.note ? <p className="mb-3 text-sm text-pretty text-warn">{s.note}.</p> : null}
      <dl className="grid grid-cols-[auto_minmax(0,1fr)] gap-x-4 gap-y-2 text-sm">
        {facts.map(([k, v]) => <div key={k} className="contents"><dt className="text-fg-3">{k}</dt><dd className="min-w-0">{v}</dd></div>)}
      </dl>
      {s.dataset ? <div className="mt-3"><OriginNote origin={made?.origin ?? s.dataset.origin} /></div> : null}
      {s.dataset?.read ? <p className="num mt-2 text-sm text-pretty text-fg-3">{int(s.dataset.kept ?? 0)} of {count(s.dataset.read, "row")} read were taken.{leftOut(s.dataset) ? ` Left out: ${leftOut(s.dataset)}.` : ""}</p> : null}
      {made?.failed && !waits ? <p className="mt-2 text-sm text-warn [overflow-wrap:anywhere]">Row {int(made.errors[0].row)} failed: {made.errors[0].error}</p> : null}
      {made && !s.dataset && leftOut(made) ? <p className="num mt-2 text-sm text-pretty text-fg-3">Left out: {leftOut(made)}.</p> : null}
      {s.pages || s.script ? <Button size="sm" className="mt-3" onClick={() => setWriting(true)}>{s.script ? "Change the blocks" : "Prepare with blocks"}</Button> : null}
      {writing ? <FlowSheet place={{ for: "pack", source: s.id }} rows={s.prepared?.in ?? (s.dataset ? s.dataset.rows : s.pages)} action="Save and prepare" onClose={() => setWriting(false)}
        use={async (script) => { await api.knowledge.act(s.id, "edit", { script: script && sent(script) }); await run("show it", async () => undefined, script ? "The pages are being prepared" : "The blocks are out of use") }} /> : null}
      {s.kind !== "upload" ? (
        <Field label="Read it again" className="mt-4" hint={nextText(s) ? nextText(s)[0].toUpperCase() + nextText(s).slice(1) : undefined}>
          {(c) => <Select {...c} className="self-start" value={s.every_h} onChange={(e) => void run("change it", () => api.knowledge.act(s.id, "edit", { every_h: Number(e.target.value) }))}>
            {intervals(s.every_h).map((i) => <option key={i.h} value={i.h}>{i.label[0].toUpperCase() + i.label.slice(1)}</option>)}
          </Select>}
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
  const fails = s.checks.filter((c) => !c.ok).length
  return (
    <Panel title="Changes" note="Each time something changed">
      {s.versions.length ? (
        <ol aria-label="Versions" className="divide-y divide-line text-sm">
          {s.versions.map((v) => <li key={v.v} className="num flex flex-wrap justify-between gap-x-3 py-1.5"><span>Version {v.v}: {foundText(v)}</span><span className="text-fg-3">{ago(v.at)}</span></li>)}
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
  const words = find.trim().toLowerCase(), hits = words ? s.page_list.filter((p) => `${p.title} ${p.key}`.toLowerCase().includes(words)) : s.page_list
  const show = (key: string | null) => setSearch(key ? { page: key } : {}, { replace: !key })
  const unread = s.page_list.filter((p) => p.error).length
  return (
    <Panel title={s.kind === "upload" ? "Files" : s.dataset ? "What was read" : "Pages"} note={unread ? `${count(unread, things(s))} could not be read last time` : undefined}
      actions={s.page_list.length > 10 ? <SearchInput label="Filter pages" className="w-44" value={find} onChange={(e) => setFind(e.target.value)} /> : null}>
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
      ) : <Empty title={words ? "No page matches" : s.kind === "upload" ? "No files yet" : "No pages yet"} className="py-6">{words ? "The filter looks at titles and addresses." : s.state === "idle" ? undefined : "They appear here while the source is read."}</Empty>}
      {hits.length > SHOWN ? <p className="num mt-2 text-sm text-fg-3">The first {SHOWN} of {int(hits.length)}. Filter to find the others.</p> : null}
      {open?.sha ? <Reader id={s.id} page={open} onClose={() => show(null)} /> : null}
    </Panel>
  )
}

/** What was read of a page: what the model would learn from, not the page as its site draws it. */
function Reader({ id, page, onClose }: { id: string; page: PageRow; onClose(): void }) {
  const got = usePoll(`knowledge-page-${id}`, async () => (await api.knowledge.page(id, page.sha!)) as PageText, { key: page.sha!, intervalMs: 3_600_000 })
  const [view, setView] = useState<"page" | "facts">("page"), facts = got.data?.facts ?? []
  return (
    <Sheet open onOpenChange={(o) => { if (!o) onClose() }} title={page.title || page.key} description={`As it was read${page.fetched ? ` ${ago(page.fetched)}` : ""}`} className="max-w-180">
      {page.url ? <p className="mb-3 text-sm"><a href={page.url} target="_blank" rel="noopener noreferrer" className="inline-flex items-center gap-1 text-fg-2 underline underline-offset-3 [overflow-wrap:anywhere]">{page.url}<IconExternalLink aria-hidden="true" className="size-4 shrink-0" /></a></p> : null}
      {facts.length ? <Segmented<"page" | "facts"> label="What to show" className="mb-3" value={view} onChange={setView} options={[{ value: "page", label: "Page" }, { value: "facts", label: "Facts", count: facts.length }]} /> : null}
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
