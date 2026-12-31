import { useCallback, useEffect, useRef, useState, type KeyboardEvent, type ReactNode } from "react"
import { Link, useBlocker, useNavigate, useParams, useSearchParams, type Location } from "react-router"
import { IconChevronLeft, IconMoon, IconNotebook, IconPlus } from "@tabler/icons-react"
import { cn } from "cn"

import { api, ApiError } from "@/api/client"
import type { NoteDetail, NotesOverview, NoteSummary } from "@/api/types"
import { Page } from "@/app/page"
import { Rows } from "@/components/motion"
import { Status } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { SearchInput } from "@/components/ui/fields"
import { Select } from "@/components/ui/select"
import { Modal, Sheet } from "@/components/ui/overlay"
import { Empty, ErrorNote, Panel, Skeleton } from "@/components/ui/panel"
import { Segmented } from "@/components/ui/segmented"
import { toast } from "@/components/ui/toast"
import { WhoDoes } from "@/features/engine/helper-panel"
import { int } from "@/lib/format"
import { getNotesSort, setNotesSort, type NotesSort } from "@/lib/storage"
import { useMediaQuery } from "@/lib/useMediaQuery"
import { usePoll } from "@/lib/usePoll"
import { useShortcuts } from "@/lib/useShortcuts"
import { message, useLoad } from "./data"
import { AskSheet } from "./AskSheet"
import { DreamBand } from "./DreamBand"
import { DreamSheet } from "./DreamSheet"
import { Editor } from "./Editor"
import { FactsSheet } from "./Facts"
import { FollowQuestion } from "./Follow"
import { InboxNote } from "./InboxNote"
import { InboxRow, ListSkeleton, NoteRow, Pager, type Filter } from "./List"
import {
  catLabel, createBody, dreamLine, dreamStage, editBody, isView, KINDS, KIND_ABOUT, kindLabel, moveSel, noteNum, notesPath, PAGE, placeKey, places, plural, projects, SEARCH_MAX, searchGroups, total as sum,
  type Fields, type Place,
} from "./model"
import { GlobalMeter, PlaceColumn, PlaceSelect } from "./Places"
import { ProjectSheet } from "./ProjectSheet"
import { Reader } from "./Reader"
import { getSpace, keepSpace, Notes, spaceLabel, spaceUsers, useNotes } from "./space"

const isNew = (l: Location) => new URLSearchParams(l.search).has("new")

export default function NotesPage() {
  const [space, setSpace] = useState(getSpace), navigate = useNavigate()
  const pick = (name: string) => { keepSpace(name); setSpace(name); void navigate("/notes") }
  return <Notes.Provider value={space ? api.notes.in(space) : api.notes}><NotesOf key={space} space={space} onSpace={pick} /></Notes.Provider>
}

function NotesOf({ space, onSpace }: { space: string; onSpace(name: string): void }) {
  const notes = useNotes()
  const params = useParams(), [search] = useSearchParams(), navigate = useNavigate()
  const category = params.category ?? "global", id = noteNum(params.note ?? null)
  const kind = search.get("kind") ?? "", tag = search.get("tag") ?? "", q = search.get("q") ?? "", creating = search.has("new")
  const inbox = category === "inbox" && !q
  const wide = useMediaQuery("(min-width: 768px)"), columns = useMediaQuery("(min-width: 1280px)")

  /* ---- reading: poll the stamp, fetch again only when it moves ---- */
  const dreaming = useRef(false)
  const stamp = usePoll(`notes:stamp:${space}`, async () => {
    const s = await notes.stamp()
    return { ...s, at: s.dream_active ? Date.now() : 0 }
  }, { intervalMs: () => (dreaming.current ? 2000 : 3000) })
  useEffect(() => { dreaming.current = !!stamp.data?.dream_active })
  const version = stamp.data ? `${stamp.data.stamp}:${stamp.data.dream_active}` : ""
  const [sort, setSort] = useState<NotesSort>(() => getNotesSort() ?? "updated")
  const view = `${category}|${q}|${kind}|${tag}|${sort}`
  const [paging, setPaging] = useState({ view, offset: 0 })
  const offset = paging.view === view ? paging.offset : 0

  const overview = useLoad("overview", version && `${version}:${stamp.data?.at}`, () => notes.overview())
  const list = useLoad(inbox ? null : `${view}|${offset}`, version, () => notes.list({
    limit: q ? SEARCH_MAX : PAGE, offset: q ? 0 : offset, q: q || undefined, kind: kind || undefined, tag: tag || undefined,
    ...(q ? {} : { sort, deleted: category === "deleted", category: isView(category) ? undefined : category }),
  }))
  const waiting = useLoad(inbox ? `inbox|${offset}` : null, version, () => notes.inbox({ limit: PAGE, offset }))
  const detail = useLoad(id && !inbox ? String(id) : null, version, () => notes.get(String(id)))
  const ov = overview.data
  const log = useLoad(ov?.dream ? "dream" : null, version, async () => (await notes.dream.log({ limit: 20 })).runs ?? [])

  // what the curator is checking stands over the notes of its project, until it is one of them
  const among = !q && !kind && !tag && !offset && !inbox && category !== "deleted"
  const checking = useLoad(among && ov?.stats?.inbox?.processing ? "checking" : null, version, () => notes.inbox({ limit: PAGE }))
  const pending = (checking.data?.items ?? []).filter((i) => i.status === "processing" && (category === "all" || i.category === category))
  // what the last dream changed, or this one so far
  const run = ov?.dream?.active ? ov.dream.run : log.data?.[0] && !log.data[0].undone && sum(log.data[0].applied) ? log.data[0].run : null
  const touched = useLoad(run ? `batch|${run}` : null, version, () => notes.batch(run!))
  const dreamed = new Set((touched.data?.revs ?? []).map((r) => noteNum(r.note_id)))

  const groups = list.data && q ? searchGroups(list.data.notes ?? [], q, ["global", "general", ...(ov ? projects(ov) : [])]) : null
  const rows = groups ? groups.flatMap((g) => g.rows) : list.data?.notes ?? []
  const items = waiting.data?.items ?? []
  const ids = inbox ? items.map((i) => noteNum(i.id) ?? 0) : rows.map((n) => n.note ?? 0)
  const summary: NoteSummary | undefined = rows.find((n) => n.note === id)
  const note: NoteDetail | undefined = detail.data?.note === id ? detail.data : summary
  const item = inbox ? items.find((i) => noteNum(i.id) === id) : undefined
  const loading = inbox ? !waiting.data : !list.data
  const loadError = inbox ? waiting.error : list.error

  const where = { kind, tag, q }
  const to = useCallback((n?: number | null, cat = category) => notesPath(cat, n, { kind, tag, q }), [category, kind, tag, q])
  const toNote = (ref: string) => notesPath(noteNum(ref) && ref.includes("#") ? ref.split("#")[0] : category, noteNum(ref), { kind, tag })
  const go = (path: string, replace = false) => void navigate(path, { replace })

  // a desktop shows a note beside the list: open the first row
  const first = ids[0]
  useEffect(() => {
    if (wide && !id && !creating && !q && first) void navigate(to(first), { replace: true })
  }, [wide, id, creating, q, first, to, navigate])

  // a link to a note that has moved, or to an alias of a project, goes where that lives now
  const known = ov?.stats?.categories
  const movedTo = !known || isView(category) ? undefined
    : known.find((c) => c.aliases?.includes(category))?.slug ?? (detail.data && detail.data.note === id && !known.some((c) => c.slug === category) ? detail.data.category : undefined)
  useEffect(() => {
    if (movedTo && movedTo !== category) void navigate(notesPath(movedTo, id, { kind, tag, q }), { replace: true })
  }, [movedTo, category, id, kind, tag, q, navigate])

  /* ---- unsaved text ---- */
  const dirty = useRef(false)
  const setDirty = useCallback((d: boolean) => { dirty.current = d }, [])
  const blocker = useBlocker(useCallback(({ currentLocation: a, nextLocation: b }: { currentLocation: Location; nextLocation: Location }) =>
    dirty.current && (a.pathname !== b.pathname || isNew(a) !== isNew(b)), []))
  const [ask, setAsk] = useState<(() => void) | null>(null)
  const guard = (then: () => void) => (dirty.current ? setAsk(() => then) : then())
  const keep = () => { setAsk(null); blocker.reset?.() }
  const discard = () => { dirty.current = false; ask?.(); setAsk(null); blocker.proceed?.() }
  useEffect(() => {
    const warn = (e: BeforeUnloadEvent) => { if (dirty.current) e.preventDefault() }
    window.addEventListener("beforeunload", warn)
    return () => window.removeEventListener("beforeunload", warn)
  }, [])

  /* ---- what is open over the page ---- */
  const [editing, setEditing] = useState<number | null>(null), [reload, setReload] = useState(0)
  if (editing !== null && editing !== id) setEditing(null)
  const isEditing = editing !== null && editing === id && !!note
  const [project, setProject] = useState<string | null>(null), [dreamOpen, setDreamOpen] = useState(false), [blockOpen, setBlockOpen] = useState(false), [askOpen, setAskOpen] = useState(false), [factsOpen, setFactsOpen] = useState(false)
  const projectRow = ov?.stats?.categories?.find((c) => c.slug === category)
  const block = useLoad(blockOpen ? "block" : null, version, () => notes.global())

  /* ---- writes ---- */
  const changed = () => stamp.refresh()
  const undo = async (batch: string) => {
    try { toast(`Undone: ${plural((await notes.undo({ batch })).reverted ?? 0, "change")} taken back`) } catch (e) { toast(`Undo failed. ${message(e)}`, { tone: "err" }) }
    changed()
  }
  const done = (text: string, batch?: string) => {
    toast(text, batch ? { action: { label: "Undo", run: () => void undo(batch) } } : {})
    changed()
  }
  const attempt = async (what: string, write: () => Promise<void>) => {
    try { await write() } catch (e) { toast(`${what} failed. ${message(e)}`, { tone: "err" }); changed() }
  }
  const save = async (fields: Fields, before: Fields) => {
    if (creating) {
      const out = await notes.create(createBody(fields))
      if (out.result?.status === "similar") throw new Error(`Nothing saved: ${String(out.result.similar)} already says nearly the same. Edit that note instead.`)
      dirty.current = false
      const made = out.result?.id ?? ""
      done(out.result?.status === "duplicate" ? `Already stored as ${made}` : `Saved ${made}`, out.batch)
      go(noteNum(made) ? notesPath(made.split("#")[0], noteNum(made)) : notesPath(category), true)
      return
    }
    const body = editBody(note!.id!, before, fields)
    if (body) {
      let out
      try { out = await notes.edit(body) } catch (e) { if (e instanceof ApiError && e.status === 409) changed(); throw e }
      done(`Saved ${note!.id}`, out.batch)
    }
    dirty.current = false
    setEditing(null)
    if (body?.category && !isView(category)) {
      const moved = await notes.get(String(id))
      go(notesPath(moved.category!, id, where), true)
    }
  }
  const remove = async (why: string) => {
    const out = await notes.delete({ id: note!.id, why: why || "deleted in the notes page" })
    done(`Deleted ${note!.id}`, out.batch)
  }
  const decide = (n: NoteSummary, follow: boolean) => attempt("Saving your answer", async () => {
    const out = await notes.decide({ id: n.id, follow })
    done(follow ? `${n.id} is followed from the next conversation on` : `${n.id} is kept as data`, out.batch)
  })
  const drop = (n: NoteSummary) => attempt("Delete", async () => { const out = await notes.delete({ id: n.id, why: "not wanted as a preference" }); done(`Deleted ${n.id}`, out.batch) })
  const restore = () => void attempt("Restore", async () => { const out = await notes.restore({ id: note!.id }); done(`Restored ${note!.id}`, out.batch) })
  const revert = (rev: number) => void attempt("Revert", async () => { const out = await notes.revert({ rev }); done(`Reverted revision ${rev}`, out.batch) })
  const inboxRestore = () => void attempt("Restore", async () => {
    const out = await notes.inboxRestore({ id: item!.id })
    done(`Restored as ${out.result?.note ?? item!.id}`, out.batch)
  })
  const inboxDismiss = async () => { await notes.inboxDismiss({ id: item!.id }); done(`Dismissed ${item!.id}`); go(to(null), true) }
  const saveProject = async (body: Record<string, unknown>) => {
    const out = await notes.project(body)
    dirty.current = false
    done(`Saved project ${catLabel(project)}`, out.batch)
    setProject(null)
  }

  /* ---- moving around ---- */
  const searchBox = useRef<HTMLInputElement>(null)
  const [typed, setTyped] = useState({ from: q, text: q })
  if (typed.from !== q) setTyped({ from: q, text: q })
  const setQuery = useCallback((text: string) => void navigate(notesPath(category, wide ? id : null, { kind, tag, q: text.trim(), create: creating }), { replace: true }), [category, wide, id, kind, tag, creating, navigate])
  useEffect(() => {
    if (typed.text.trim() === q) return
    const timer = setTimeout(() => setQuery(typed.text), 300)
    return () => clearTimeout(timer)
  }, [typed.text, q, setQuery])
  const clearSearch = () => { setTyped({ from: q, text: "" }); searchBox.current?.blur(); if (q) setQuery("") }
  const searchKeys = (e: KeyboardEvent) => { if (e.key === "Escape") { e.preventDefault(); clearSearch() } }
  const filter = (f: Filter) => go(notesPath(category, wide ? id : null, { ...where, ...f }))
  const newNote = () => guard(() => { setEditing(null); go(notesPath(category, null, { kind, tag, create: true })) })
  const cancel = () => guard(() => { if (creating) go(to(null), true); else setEditing(null) })
  const step = (by: 1 | -1) => {
    const next = moveSel(ids, id, by)
    if (next !== null && next !== id) go(to(next, q ? rows.find((n) => n.note === next)?.category ?? category : category), true)
  }
  const canEdit = !!note && !note.deleted && !inbox && !creating
  const keys = (run: () => void) => (e: globalThis.KeyboardEvent) => { e.preventDefault(); run() }
  const busyKeys = creating || isEditing
  useShortcuts({
    "/": keys(() => searchBox.current?.select()),
    j: keys(() => { if (!busyKeys) step(1) }),
    k: keys(() => { if (!busyKeys) step(-1) }),
    e: keys(() => { if (canEdit && !busyKeys) setEditing(id) }),
    n: keys(() => { if (!busyKeys) newNote() }),
    Escape: () => { if (busyKeys) cancel(); else if (q) clearSearch(); else if (!wide && id) go(to(null)) },
  }, !project && !dreamOpen && !blockOpen && !askOpen && !factsOpen && !ask && blocker.state !== "blocked")

  /* ---- drawing ---- */
  if (space && !ov && [stamp.error, overview.error].some((e) => e instanceof ApiError && e.status === 404)) {
    return <Page title="Notes"><Empty icon={<IconNotebook />} title={`There are no notes named ${space}`} action={<Button size="sm" onClick={() => onSpace("")}>Open the shared notes</Button>}>No alias has them any more.</Empty></Page>
  }
  if (overview.error && !ov && overview.error instanceof ApiError && overview.error.status === 404) {
    return <Page title="Notes"><Empty icon={<IconNotebook />} title="This model has no notes">Load a model with notes turned on (--mini-tools-notes) to see what agents remember.</Empty></Page>
  }
  const failed = stamp.error ?? overview.error
  const allPlaces = ov ? places(ov) : [], active = placeKey(category, kind, tag)
  // "All mistakes" sets the kind, "All notes" drops it; a place left while searching ends the search
  const placeHref = (p: Place) => notesPath(p.category, null, p.key === "all:mistake" ? { kind: "mistake" } : p.key === "all" ? { tag } : { kind, tag })
  const open = id !== null || creating
  const total = inbox ? waiting.data?.total ?? 0 : list.data?.total ?? 0, toReview = allPlaces.find((p) => p.key === "inbox")?.count ?? 0
  // a search result names its project unless the group above it already does
  const row = (n: NoteSummary, showProject: boolean) => (
    <NoteRow key={n.note} note={n} q={q} on={n.note === id && !creating} to={to(n.note, q ? n.category : category)} onFilter={filter} showProject={showProject} dreamed={dreamed.has(n.note ?? 0)} />
  )
  const defaults = { category: isView(category) ? "" : category, kind: kind || (category === "global" ? "pref" : "fact") }
  const editor = (n?: NoteSummary) => (
    <Editor key={`${n?.note ?? "new"}:${reload}`} note={n} current={n && detail.data} defaults={defaults} categories={ov ? ["global", "general", ...projects(ov)] : []} tags={(ov?.tags ?? []).map((t) => t.tag)}
      onDirty={setDirty} onSave={save} onCancel={cancel} onReload={() => { dirty.current = false; setReload(reload + 1) }} />
  )

  let reader: ReactNode
  if (creating) reader = editor()
  else if (inbox) reader = item ? <InboxNote key={item.id} item={item} href={toNote} onRestore={inboxRestore} onDismiss={inboxDismiss} />
    : loading ? loadError || failed ? null : <Skeleton className="h-40" /> : id ? <Empty title="Not in the inbox any more">It was dismissed, or the link is old.</Empty>
    : <Empty title="No inbox note selected">Pick one to compare what the agent wrote with what the curator made of it.</Empty>
  else if (isEditing) reader = editor(note)
  else if (note) reader = <Reader key={note.id} note={note} q={q} href={toNote} onFilter={filter} onEdit={() => setEditing(id)} onDelete={remove} onRestore={restore} onRevert={revert} onDecide={(follow) => void decide(note, follow)} version={version} onChanged={changed} />
  else if (id && detail.error) reader = <ErrorNote>This note could not be opened: {message(detail.error)}</ErrorNote>
  else if (id || (loading && !loadError && !failed)) reader = <div className="grid gap-3"><Skeleton className="h-7 w-2/3" /><Skeleton className="h-40" /></div>
  else if (loading) reader = null
  else reader = <Empty icon={<IconNotebook />} title="No note selected">Pick one in the list. <span className="max-md:hidden">Press / to search, n to write one.</span></Empty>

  let empty: ReactNode = null
  if (!loading && !ids.length) {
    if (inbox) empty = <Empty title="The inbox is empty">No note is waiting for the curator, and none was rejected.</Empty>
    else if (q || kind || tag) empty = <Empty title={q ? `Nothing matches “${q}”` : "No note matches this filter"}
      action={<Button size="sm" onClick={() => (q ? clearSearch() : go(notesPath(category)))}>{q ? "Clear search" : "Clear filter"}</Button>}>{q && (kind || tag) ? "The kind or tag filter is on as well." : undefined}</Empty>
    else if (category === "deleted") empty = <Empty title="Nothing deleted">Deleted notes stay here and can be restored.</Empty>
    else empty = <Empty title={category === "all" ? "No notes yet" : `No notes in ${catLabel(category)} yet`} action={<Button size="sm" onClick={newNote}>Write a note</Button>}>Agents save notes while they work. You can also write one.</Empty>
  }

  const dream = ov?.dream
  const spaces = ov?.spaces ?? [], here = spaces.find((s) => s.name === space)
  const spacePick = spaces.length > 1 || space ? (
    <div className="shrink-0">
      <Select aria-label="Whose notes" className="w-full" value={space} onChange={(name) => guard(() => { dirty.current = false; onSpace(name) })}
        options={spaces.map((s) => ({ value: s.name, title: spaceLabel(s), about: spaceUsers(s) }))} />
      {here ? <p className="mt-1 px-0.5 text-sm text-fg-3">{spaceUsers(here)}</p> : null}
    </div>
  ) : null
  return (
    <Page title="Notes" fill
      note={dream ? (
        <button type="button" onClick={() => setDreamOpen(true)} className="flex min-h-7 items-center gap-2 rounded-sm text-left text-sm text-fg-3 hover:text-fg">
          {dream.active ? <Status tone="ember" live>{null}</Status> : <IconMoon aria-hidden="true" className="size-4 shrink-0" />}
          <span className="max-md:hidden">{dreamLine(dream, log.data && (log.data[0] ?? null))}</span>
          <span className="underline underline-offset-3 md:hidden">{dreamLine(dream, log.data && (log.data[0] ?? null)).split(/[:·]/)[0].trim()}</span>
        </button>
      ) : undefined}
      actions={<>
        <Button onClick={() => setAskOpen(true)}>Ask</Button>
        <Button onClick={() => setFactsOpen(true)}>Facts</Button>
        {dream ? <Button className="max-md:hidden" onClick={() => setDreamOpen(true)}>Dream</Button> : null}
        <Button aria-label="New note" variant={busyKeys ? "secondary" : "primary"} onClick={newNote}><IconPlus /><span>New<span className="max-sm:hidden"> note</span></span></Button>
      </>}>
      <div className="flex h-full min-h-0 flex-col gap-3">
        {failed ? <ErrorNote>{ov ? "Notes may be out of date: " : "Notes cannot be read: "}{message(failed)}. Trying again every few seconds.</ErrorNote> : null}
        {ov?.asked?.length ? <FollowQuestion key={ov.asked[0].id} className={cn(open && "max-md:hidden")} asked={ov.asked} onDecide={decide} onDelete={drop} /> : null}
        {ov?.dream ? <DreamBand dream={ov.dream} last={log.data && (log.data[0] ?? null)} className={cn("shrink-0", open && "max-md:hidden")} /> : null}
        {columns ? null : (
          <div className={cn("grid gap-2 md:max-w-88", open && "max-md:hidden")}>{spacePick}{ov ? <PlaceSelect places={allPlaces} active={active} onPick={(p) => go(placeHref(p))} /> : <Skeleton className="h-9" />}</div>
        )}
        <div className="grid min-h-0 flex-1 gap-4 xl:grid-cols-[13.5rem_minmax(0,1fr)]">
          {columns ? <div className="flex min-h-0 flex-col gap-3 [&>nav]:flex-1">{spacePick}{ov ? <PlaceColumn places={allPlaces} active={active} dreaming={dream?.active ? dreamStage(dream.step).detail : undefined} overview={ov} href={placeHref} /> : <Skeleton />}</div> : null}
          <Panel className="min-h-0" bodyClassName="overflow-hidden grid min-h-0 p-0 pt-0 md:grid-cols-[18rem_minmax(0,1fr)] lg:grid-cols-[22rem_minmax(0,1fr)]">
            <div className={cn("flex min-h-0 min-w-0 flex-col md:border-r md:border-line", open && "max-md:hidden")}>
              <header className="border-b border-line px-4 pt-3 pb-3">
                <div className="flex min-h-7.5 flex-wrap items-baseline gap-x-2">
                  <h2 className="min-w-0 text-lg font-semibold break-words">{q ? "Search results" : catLabel(active === "all:mistake" ? "All mistakes" : category)}</h2>
                  {loading ? null : <span className="num text-sm text-fg-3">{inbox ? `${plural(total, "note")}${toReview ? `, ${int(toReview)} to review` : ""}` : plural(q ? ids.length : total, "note")}</span>}
                  {!q && projectRow && !projectRow.reserved ? <Button size="sm" variant="ghost" className="-mr-2 ml-auto self-center" onClick={() => setProject(category)}>Edit project</Button> : null}
                </div>
                {q ? <p role="status" className="text-sm text-fg-3">{loading && !loadError ? "Searching all notes…" : "Across all notes"}</p>
                  : inbox ? <div><p className="text-sm text-fg-3">What agents wrote, checked by the curator before it is stored.</p><WhoDoes jobs={["notes-curator"]} /></div>
                  : <>
                    {projectRow?.about ? <p className="text-sm text-fg-2">{projectRow.about}</p> : null}
                    {projectRow?.aliases?.length ? <p className="text-sm text-fg-3 max-md:hidden">Also known as {projectRow.aliases.join(", ")}</p> : null}
                  </>}
                {!q && category === "global" && ov?.global ? (
                  <div className="mt-1 flex items-center gap-3">
                    {columns ? <p className="min-w-0 flex-1 text-sm text-fg-2">Sent to every new conversation{space ? " of these aliases" : ""}.</p> : <GlobalMeter block={ov.global} className="min-w-0 flex-1" />}
                    <Button size="sm" variant="ghost" className="-mr-2 shrink-0" onClick={() => setBlockOpen(true)}>Show block</Button>
                  </div>
                ) : null}
                <SearchInput ref={searchBox} label="Search all notes" className="mt-2.5" value={typed.text} onChange={(e) => setTyped({ from: q, text: e.target.value })} onKeyDown={searchKeys} />
                {inbox ? null : (
                  <>
                    {wide ? <Segmented label="Kind" className="mt-2 flex [&_button]:flex-1 [&_button]:justify-center" value={kind} onChange={(k) => filter({ kind: k })}
                      options={[{ value: "", label: "All" }, ...KINDS.map((k) => ({ value: k as string, label: kindLabel(k) }))]} /> : null}
                    <div className="mt-2 flex gap-2">
                      {wide ? null : (
                        <Select aria-label="Kind" className="min-w-0 flex-1" value={kind} onChange={(k) => filter({ kind: k })}
                          options={[{ value: "", title: "All kinds" }, ...KINDS.map((k) => ({ value: k, title: kindLabel(k), about: KIND_ABOUT[k] }))]} />
                      )}
                      <Select aria-label="Tag" className="min-w-0 flex-1" value={tag} onChange={(t) => filter({ tag: t })} options={[
                        { value: "", title: "All tags" }, ...(ov?.tags ?? []).map((t) => ({ value: t.tag, title: `#${t.tag}`, about: `${int(t.notes)} ${t.notes === 1 ? "note" : "notes"}` })),
                        ...(tag && !ov?.tags?.some((t) => t.tag === tag) ? [{ value: tag, title: `#${tag}`, about: "0 notes" }] : [])]} />
                      <Select aria-label="Sort by" className="min-w-0 flex-1" disabled={!!q} value={sort} onChange={(v) => { const s = v as NotesSort; setSort(s); setNotesSort(s) }} options={[
                        { value: "updated", title: "Updated", about: "Last changed first." }, { value: "hits", title: "Most used", about: "Those the agents read most." }, { value: "created", title: "Newest", about: "Last written first." }]} />
                    </div>
                  </>
                )}
              </header>
              <div className="min-h-0 flex-1 overflow-y-auto max-md:pb-16">
                {loadError ? <div className="p-3"><ErrorNote>The list could not be read: {message(loadError)}</ErrorNote></div> : null}
                {loading ? (loadError ? null : <ListSkeleton />) : (pending.length ? null : empty) ?? (
                  inbox ? <Rows key="inbox" className="divide-y divide-line">{items.map((i) => <InboxRow key={i.id} item={i} on={noteNum(i.id) === id} to={to(noteNum(i.id))} />)}</Rows>
                    : groups ? groups.map((g) => (
                      <section key={g.label} aria-label={g.label}>
                        <h3 className="flex justify-between border-y border-line px-4 py-1.5 text-sm text-fg-3"><span>{g.label}</span><span className="num">{g.rows.length}</span></h3>
                        <ul className="divide-y divide-line">{g.rows.map((n) => row(n, g.related))}</ul>
                      </section>
                    )) : <Rows key={`${view}|${offset}`} className="divide-y divide-line">{pending.map((i) => <InboxRow key={i.id} item={i} checking on={false} to={notesPath("inbox", noteNum(i.id))} />)}{rows.map((n) => row(n, category === "all" || category === "deleted"))}</Rows>
                )}
              </div>
              {q ? null : <Pager total={total} offset={offset} size={PAGE} onGo={(o) => { setPaging({ view, offset: o }); if (id) go(to(null), true) }} />}
            </div>
            <div key={`${category}:${id ?? "new"}`} className={cn("arrive min-h-0 min-w-0 overflow-y-auto p-4 pb-20 lg:px-6", !open && "max-md:hidden")}>
              <Link to={to(null)} replace={false} className="mb-3 -ml-1 inline-flex min-h-9 items-center gap-1 rounded-md pr-2 font-medium text-fg-2 md:hidden"><IconChevronLeft className="size-4" />{q ? "Search results" : catLabel(category)}</Link>
              {reader}
            </div>
          </Panel>
        </div>
      </div>

      <Modal open={ask !== null || blocker.state === "blocked"} onOpenChange={(o) => { if (!o) keep() }} title="Discard unsaved changes?" description="What you typed has not been saved."
        footer={<><Button autoFocus onClick={keep}>Keep editing</Button><Button variant="danger" onClick={discard}>Discard changes</Button></>} />
      {project && ov?.stats?.categories?.some((c) => c.slug === project) ? (
        <ProjectSheet project={ov.stats.categories.find((c) => c.slug === project)!} onDirty={setDirty} onSave={saveProject} onClose={() => guard(() => setProject(null))} />
      ) : null}
      {dream ? <DreamSheet open={dreamOpen} onOpenChange={setDreamOpen} dream={dream} runs={log.data} runsError={log.error} onChanged={changed} /> : null}
      <FactsSheet open={factsOpen} onOpenChange={setFactsOpen} version={version} href={toNote} onChanged={changed} />
      <AskSheet open={askOpen} onOpenChange={setAskOpen} href={toNote} />
      <Sheet open={blockOpen} onOpenChange={setBlockOpen} title="Global block" description={`The exact text every new conversation ${space ? "of these aliases " : ""}receives. Running conversations keep the block they started with.`}>
        {ov?.global ? <GlobalBlockMeter block={ov.global} /> : null}
        {block.error ? <ErrorNote>The block could not be read: {message(block.error)}</ErrorNote> : null}
        {block.data ? <pre ref={focusOnMount} tabIndex={-1} className="mt-4 font-mono text-sm leading-6 break-words whitespace-pre-wrap text-fg-2 outline-none">{block.data.text || "(empty)"}</pre> : block.error ? null : <Skeleton className="mt-4 h-40" />}
      </Sheet>
    </Page>
  )
}

/* A dialog would focus its Close button, whose tooltip then takes the first Esc: focus the content instead. */
const focusOnMount = (el: HTMLElement | null) => el?.focus({ preventScroll: true })

const GlobalBlockMeter = ({ block }: { block: NonNullable<NotesOverview["global"]> }) => (
  <>
    <GlobalMeter block={block} />
    <p className="mt-1 text-sm text-fg-3">Revision {block.rev ?? "–"}. A write past {int(block.cap)} tokens is refused; the dream shrinks the block to {int(block.target)}.</p>
  </>
)
