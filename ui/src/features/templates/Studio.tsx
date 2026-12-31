/** One template: its text with what the server says about it, and beside it the prompt it makes, the checks, a try, its versions, who uses it and the docs. */
import { useEffect, useMemo, useRef, useState } from "react"
import { useNavigate, useSearchParams } from "react-router"
import { IconArrowsDiagonal, IconArrowsDiagonalMinimize2, IconBook2, IconChecklist, IconCode, IconCopyPlus, IconDotsVertical, IconDownload, IconEye, IconHistory, IconLayoutSidebarLeftCollapse, IconLayoutSidebarLeftExpand, IconPencil, IconPlayerPlay, IconPlugConnected, IconTrash } from "@tabler/icons-react"
import { cn } from "cn"

import { api } from "@/api/client"
import { Page } from "@/app/page"
import { Swap } from "@/components/motion"
import { Badge } from "@/components/ui/badge"
import { Button, IconButton } from "@/components/ui/button"
import { Input } from "@/components/ui/fields"
import { Menu, Modal } from "@/components/ui/overlay"
import { ErrorNote, Panel, Skeleton } from "@/components/ui/panel"
import { PartTabs, type Part } from "@/components/ui/part-tabs"
import { toast } from "@/components/ui/toast"
import { errorText } from "@/features/models/domain"
import { useMediaQuery } from "@/lib/useMediaQuery"
import { usePoll } from "@/lib/usePoll"
import { DeleteTemplate, exportFile, refusal, RenameTemplate, saveTemplate, type Start } from "./actions"
import { Checks } from "./Checks"
import { Diff } from "./Diff"
import { Docs } from "./Docs"
import { ORIGINAL, STATUS, type Check, type Checked, type Row, type TemplatesData, type Whole } from "./domain"
import { draftOf, keepDraft, useDrafts } from "./drafts"
import { useWords, type Put } from "./feed"
import { JinjaEditor, type Hand } from "./JinjaEditor"
import { useLeave } from "./Leave"
import { Preview, useView } from "./Preview"
import { stopRun } from "./runs"
import { Try } from "./Try"
import { Use } from "./Use"
import { useLatest } from "./useLatest"
import { Versions } from "./Versions"

type Side = "text" | "preview" | "checks" | "try" | "versions" | "use" | "docs"
export interface StudioProps { id: string; data: TemplatesData; put: Put; begin(start: Start): void; /** The list stands beside it: null when there is no room for that. */ list: { open: boolean; toggle(): void } | null; back: React.ReactNode }

/** The original, or one of the server's whose text is read first. */
export function Studio(props: StudioProps) {
  const { id, data, back } = props, row = data.templates.find((t) => t.id === id), own = id !== ORIGINAL
  const feed = usePoll(`chat-template ${id}`, async () => (own ? ((await api.chatTemplates.get(id)) as Whole) : null), { intervalMs: 30_000, key: row?.rev ?? 0 }), [just, setJust] = useState<Whole | null>(null)
  // what was saved here stands at once, until it is read again: the editor stays as it is, with its undo
  const read = feed.data ?? undefined, whole = !own ? undefined : just && just.rev > (read?.rev ?? 0) ? just : read
  if (own && !whole) return (
    <Page title={row?.name ?? id} note={back} fill>{feed.error && !whole ? <ErrorNote action={<Button size="sm" onClick={feed.refresh}>Try again</Button>}>The template did not load: {errorText(feed.error)}</ErrorNote> : <div aria-busy="true" className="grid h-full gap-4 lg:grid-cols-2"><Skeleton className="h-full" /><Skeleton className="h-full" /></div>}</Page>
  )
  return <Work {...props} row={row ?? whole} whole={whole} keep={(now, source) => { if (whole) setJust({ ...whole, ...now, source, versions: [{ rev: now.rev, at: now.updated, sha: now.sha }, ...whole.versions] }); feed.refresh() }} refresh={feed.refresh} />
}

function Work({ id, data, put, begin, list, back, row, whole, keep, refresh }: StudioProps & { row?: Row; whole?: Whole; /** What a save here made. */ keep(now: Row, source: string): void; refresh(): void }) {
  const navigate = useNavigate(), wide = useMediaQuery("(min-width: 64rem)"), drafts = useDrafts(), words = useWords().data, [view, setView] = useView()
  const saved = whole?.source ?? data.original.source, draft = whole ? drafts[id] : undefined, text = draft?.source ?? saved, dirty = !!draft && draft.source !== saved, behind = dirty && !!row && row.rev > draft.rev
  const [params, setParams] = useSearchParams(), asked = params.get("side") as Side | null, side: Side = asked && (asked !== "text" || !wide) ? asked : wide ? "preview" : "text"
  const go = (to: Side) => setParams((p) => { p.set("side", to); return p }, { replace: true })
  const [spaces, setSpaces] = useState(false), [large, setLarge] = useState(false), [note, setNote] = useState(""), [busy, setBusy] = useState(false), [failed, setFailed] = useState(""), [stopped, setStopped] = useState<Check[] | null>(null), [conflict, setConflict] = useState<{ theirs: Whole } | null>(null), [open, setOpen] = useState<"rename" | "delete" | null>(null)
  const [cursor, setCursor] = useState<{ line: number; word: string | null } | null>(null), [show, setShow] = useState(0), [doc, setDoc] = useState({ word: "", n: 0 }), [notKept, setNotKept] = useState(false), hand = useRef<Hand>(null)
  const check = useLatest(text, async (source, signal) => (await api.chatTemplates.check(source, signal)) as Checked), found = useMemo(() => (check.value ? { of: check.of, checked: check.value } : null), [check.value, check.of]), stale = check.of !== text, bad = check.value?.checks.filter((c) => c.level !== "ok").length ?? 0, stops = !!check.value && (!!check.value.error || check.value.checks.some((c) => c.level === "stop"))
  useEffect(() => stopRun, [])          // leaving ends the replies on the server

  const change = (source: string) => { if (!whole) return; const to = source === saved ? null : { source, rev: draft?.rev ?? whole.rev, at: Date.now() / 1000 }; setNotKept(!keepDraft(id, to)); setFailed(""); setStopped(null) }
  /** What a save needs beside the text; `over`: also when somebody else saved in the meantime. */
  const save = async (over?: number): Promise<boolean> => {
    if (!whole || !row || busy) return false
    const source = draftOf(id)?.source ?? saved
    setBusy(true); setFailed(""); setStopped(null)
    let ok = false
    try {
      const now = await saveTemplate(id, { name: row.name, about: row.about, source, note: note.trim() || undefined, rev: over ?? draft?.rev ?? whole.rev })
      saveDone(source, now); ok = true
    } catch (e) { await refused(e) }
    setBusy(false)
    return ok
  }
  const saveDone = (source: string, now: Row) => {
    keep(now, source); put(id, now); setNote(""); setConflict(null); toast(`Saved ${now.name}, version ${now.rev}`)
    const typed = draftOf(id)
    keepDraft(id, !typed || typed.source === source ? null : { ...typed, rev: now.rev })          // typed on in the meantime
  }
  const refused = async (e: unknown) => {
    const r = refusal(e)
    if (r?.checks) { setStopped(r.checks); go("checks") }
    else if (r) await compare()
    else setFailed(errorText(e))
  }
  const compare = async () => { try { setConflict({ theirs: (await api.chatTemplates.get(id)) as Whole }) } catch (e) { setFailed(errorText(e)) } }
  const drop = () => { const was = draft; keepDraft(id, null); setFailed(""); setStopped(null); if (was) toast("Changes discarded", { action: { label: "Undo", run: () => { keepDraft(id, was) } } }) }
  const leave = useLeave(dirty, { save: () => save(), drop: () => keepDraft(id, null) })
  const goTo = (line: number, column?: number) => {
    if (large) setLarge(false)
    if (!wide) go("text")
    // after the editor is there again
    requestAnimationFrame(() => requestAnimationFrame(() => hand.current?.goTo(line, column)))
  }
  const read = (word: string) => { setDoc((d) => ({ word, n: d.n + 1 })); go("docs") }
  const toPrompt = () => { setView({ as: "prompt" }); go("preview"); setShow((n) => n + 1) }

  const parts: Part<Side>[] = [
    ...(wide ? [] : [{ value: "text", label: "Text", icon: <IconCode />, changed: dirty } as Part<Side>]), { value: "preview", label: "Preview", icon: <IconEye /> }, { value: "checks", label: "Checks", icon: <IconChecklist />, bad: stops, state: bad && !stops ? String(bad) : undefined },
    { value: "try", label: "Try", icon: <IconPlayerPlay /> }, ...(whole ? [{ value: "versions", label: "Versions", icon: <IconHistory /> } as Part<Side>] : []), { value: "use", label: "Use", icon: <IconPlugConnected />, state: row?.used_by.length ? String(row.used_by.length) : undefined }, { value: "docs", label: "Docs", icon: <IconBook2 /> }]
  const shown = parts.some((p) => p.value === side) ? side : "preview"
  const editor = (
    <Panel className="h-full min-h-0 max-lg:h-[calc(100dvh-17rem)] max-lg:min-h-96" title={whole ? "Text" : "Text, read only"} note={<span className="num">{text.trimEnd().split("\n").length} lines</span>} bodyClassName="flex flex-col p-0 pt-0"
      actions={<><Button size="sm" variant="ghost" aria-pressed={spaces} title="A strong line end reaches the model, a pale one is taken away" className={cn("max-lg:hidden", spaces && "bg-raised text-fg")} onClick={() => setSpaces(!spaces)}>Spaces</Button>{dirty ? <Button size="sm" variant="ghost" onClick={drop}>Discard changes</Button> : null}</>}>
      <div className="min-h-0 flex-1 border-y border-line"><JinjaEditor key={id} label={whole ? "The template" : "The original template"} text={text} setText={change} readOnly={!whole} plain={!wide} words={words} found={found} spaces={spaces} hand={hand} invalid={!stale && !!check.value?.error} onCursor={(line, word) => setCursor({ line, word })} onHelp={read} onSave={() => void save()} /></div>
      <div className="flex min-h-11 flex-wrap items-center gap-x-3 gap-y-1.5 px-3 py-1.5 text-sm">
        <span className="num flex min-w-0 flex-1 flex-wrap items-center gap-x-1.5 text-fg-3 max-lg:hidden">{cursor ? <>Line {cursor.line}<button type="button" className="min-h-7 rounded-sm underline underline-offset-3 hover:text-fg" onClick={toPrompt}>in the prompt</button>{cursor.word ? <button type="button" title="F1" className="min-h-7 rounded-sm underline underline-offset-3 hover:text-fg" onClick={() => read(cursor.word!)}>about <code className="font-mono">{cursor.word}</code></button> : null}</> : "Ctrl Space offers words, F1 explains one."}</span>
        {whole ? <form className="flex min-w-0 items-center gap-2 max-lg:flex-1" onSubmit={(e) => { e.preventDefault(); void save() }}>
          {dirty ? <Input aria-label="Note for this version" placeholder="Note, if you like" maxLength={200} className="h-7.5 w-36 min-w-0 px-2 text-sm max-lg:flex-1" value={note} onChange={(e) => setNote(e.target.value)} /> : null}
          <Button type="submit" size="sm" variant="primary" disabled={!dirty || busy}>{busy ? "Saving…" : "Save template"}</Button>
        </form> : <Button size="sm" variant="primary" onClick={() => begin({ from: ORIGINAL })}><IconCopyPlus />Make a copy</Button>}
      </div>
    </Panel>
  )
  const beside = (
    <Panel className="min-h-0 flex-1" bodyClassName={cn("pt-4", shown === "preview" || shown === "docs" ? "min-h-0 max-lg:min-h-fit" : "overflow-y-auto max-lg:overflow-visible")}>
      <div id="side" role="tabpanel" aria-labelledby={`side-${shown}`} className={cn(shown === "preview" || shown === "docs" ? "h-full min-h-0 max-lg:h-auto" : "")}>
        <Swap id={shown} order={parts.findIndex((p) => p.value === shown)} className={shown === "preview" || shown === "docs" ? "h-full min-h-0 max-lg:h-auto" : undefined}>
        {shown === "preview" ? <Preview source={text} view={view} setView={setView} spaces={spaces} setSpaces={setSpaces} line={cursor?.line ?? null} show={show} goTo={goTo} />
          : shown === "checks" ? <>{stopped ? <div className="mb-3"><ErrorNote action={<Button size="sm" onClick={() => begin({ source: text, what: "The text on screen", name: `${row!.name}, new` })}>Save it as a new one</Button>}>Not saved: {row?.used_by.join(", ")} {row?.used_by.length === 1 ? "uses" : "use"} it, and this stops it: {stopped.filter((c) => c.level === "stop").map((c) => c.title).join(", ")}.</ErrorNote></div> : null}
            <Checks got={check} stale={stale} goTo={goTo} fix={whole ? (n) => { if (hand.current?.fix(n) === false) toast("The text has changed there. Wait for the next check.") } : null} read={read} look={(sample) => { setView({ sample, settings: {} }); go("preview") }} /></>
          : shown === "try" ? <Try name={row?.name ?? "Original"} mine={dirty ? { source: text } : { id }} usedBy={row?.used_by ?? []} words={words} blocked={check.value?.error && !stale ? "It cannot be read yet. Repair that first." : ""} />
          : shown === "versions" && whole ? <Versions whole={whole} original={data.original.source} screen={text} dirty={dirty} restore={async (v, source) => { const now = await saveTemplate(id, { name: row!.name, about: row!.about, source, note: `Version ${v.rev} again`, rev: whole.rev }); keep(now, source); put(id, now); keepDraft(id, null); toast(`${now.name} is version ${v.rev} again`) }} />
          : shown === "use" ? <Use row={row} data={data} put={put} dirty={dirty} />
          : <Docs at={doc} insert={whole ? (code) => { if (wide) hand.current?.insert(code); else change(`${text.replace(/\n*$/, "\n")}${code}\n`) } : null} begin={(source, title) => begin({ source, what: `The example “${title}”` })} />}
        </Swap>
      </div>
    </Panel>
  )
  return (
    <Page title={row?.name ?? "Original"} fill={wide} note={<span className="flex flex-wrap items-center gap-x-3 gap-y-1">{list?.open || (wide && !list) ? null : back}{row ? <Badge tone={STATUS[row.status].tone}>{STATUS[row.status].word}</Badge> : null}{dirty ? <Badge tone="warn">Unsaved changes</Badge> : null}{row?.about ? <span className="max-w-xl truncate max-lg:hidden" title={row.about}>{row.about}</span> : row ? null : "What every alias gets that has no other"}</span>} actions={<>
      {list ? <IconButton label={list.open ? "Hide the list" : "Show the list"} aria-expanded={list.open} onClick={list.toggle}>{list.open ? <IconLayoutSidebarLeftCollapse /> : <IconLayoutSidebarLeftExpand />}</IconButton> : null}
      <Menu trigger={<IconButton label="More actions"><IconDotsVertical /></IconButton>} items={[
        { label: "Make a copy", icon: <IconCopyPlus />, onSelect: () => begin(dirty ? { source: text, what: "The text on screen", name: `${row!.name}, copy` } : { from: id, name: row ? `${row.name}, copy` : "" }) }, { label: "Export as a file", icon: <IconDownload />, onSelect: () => exportFile(id, text) },
        ...(whole ? [{ label: "Rename", icon: <IconPencil />, onSelect: () => setOpen("rename") }, null, { label: "Delete template", icon: <IconTrash />, danger: true, onSelect: () => setOpen("delete") }] : [])]} />
    </>}>
      <div className={cn("flex flex-col gap-3", wide && "h-full min-h-0")}>
        {behind ? <ErrorNote action={<Button size="sm" onClick={() => void compare()}>Compare the two</Button>}>This template was saved somewhere else in the meantime. Your text is still here.</ErrorNote> : null}
        {failed ? <ErrorNote>Not saved: {failed}</ErrorNote> : null}
        {notKept ? <ErrorNote>This browser did not take the draft, so it lasts only until the page is closed. Save it.</ErrorNote> : null}
        {row && !row.fits ? <ErrorNote>It was made for another family of models than {data.family}, so no alias can use it now.</ErrorNote> : null}
        <div className={cn("flex min-h-0 flex-col gap-3", wide && "flex-1", wide && !large && "grid grid-cols-[minmax(0,1.08fr)_minmax(0,1fr)] grid-rows-[minmax(0,1fr)] gap-4")}>
          {wide ? <div className={cn("min-h-0 min-w-0", large && "hidden")}>{editor}</div> : null}
          <div className="flex min-h-0 min-w-0 flex-1 flex-col gap-3">
            <div className="flex items-start gap-2"><div className="min-w-0 flex-1"><PartTabs label="Beside the text" panel="side" value={shown} onChange={go} parts={parts} /></div>
              {wide ? <IconButton label={large ? "Back beside the text" : "Use the whole width"} aria-pressed={large} className="mt-1.5" onClick={() => setLarge(!large)}>{large ? <IconArrowsDiagonalMinimize2 /> : <IconArrowsDiagonal />}</IconButton> : null}</div>
            {shown === "text" ? editor : beside}
          </div>
        </div>
      </div>
      {conflict ? (
        <Modal open onOpenChange={(o) => { if (!o) setConflict(null) }} size="large" title="It was saved somewhere else" description={`Version ${conflict.theirs.rev} is newer than the one you began with. Lines with − are only there, lines with + are only in your text.`}
          footer={<div className="flex flex-wrap justify-end gap-2"><Button onClick={() => setConflict(null)}>Go on writing</Button><Button onClick={() => { keepDraft(id, null); put(id, conflict.theirs); refresh(); setConflict(null) }}>Take the newer one</Button><Button variant="primary" disabled={busy} onClick={() => void save(conflict.theirs.rev)}>Save mine as the newest</Button></div>}>
          <Diff from={conflict.theirs.source} to={text} label="The newer one against your text" />
        </Modal>
      ) : null}
      {open === "rename" && row && whole ? <RenameTemplate row={row} source={whole.source} put={put} onClose={() => setOpen(null)} done={(now) => { refresh(); const d = draftOf(id); if (d && d.rev === row.rev) keepDraft(id, { ...d, rev: now.rev }) }} /> : null}
      {open === "delete" && row ? <DeleteTemplate row={row} put={put} onClose={() => setOpen(null)} gone={() => leave.freely(() => void navigate("/templates", { replace: true }))} /> : null}
      {leave.dialog}
    </Page>
  )
}
