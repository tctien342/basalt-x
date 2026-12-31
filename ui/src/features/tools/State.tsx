/** What a tool keeps between its runs, or all of them together: every entry with its value, to read, change, add and take away. A change here is saved at once. */
import { useEffect, useState, type ReactNode } from "react"
import { Link } from "react-router"
import { IconChevronRight, IconEraser, IconPlus, IconTrash } from "@tabler/icons-react"

import { api } from "@/api/client"
import { Button } from "@/components/ui/button"
import { Field, Input, Textarea } from "@/components/ui/fields"
import { ListSearch, NothingFound, useFind } from "@/components/ui/find"
import { Confirm } from "@/components/ui/overlay"
import { ErrorNote, Panel, Skeleton } from "@/components/ui/panel"
import { toast } from "@/components/ui/toast"
import { errorText } from "@/features/models/domain"
import { useUnsaved } from "@/features/train/unsaved"
import { ago, bytes, int } from "@/lib/format"
import { usePoll } from "@/lib/usePoll"
import { useNow } from "@/lib/useNow"
import { ALL, isExact, jsonOf, KEY_MAX, type Entry, type StateData, type Tool, type ToolsData } from "./domain"
import { toolLink } from "./List"

const size = (b: number) => (b < 1024 ? `${b} B` : bytes(b)), PAGE = 100
type Change = Parameters<typeof api.tools.setState>[1]
/** `at`: when the entry was last changed as this text was begun; 0: there was none. */
interface Typed { text: string; at: number }

/** `of`: the tool, or ALL. `mark`: what is different when the state may have changed. `typing`: there is text here that is not saved. */
export function StatePanel({ of, title, mark, empty, typing, children }: { of: string; title: string; mark: string; empty: ReactNode; typing(on: boolean): void; children?: ReactNode }) {
  const feed = usePoll(`tool-state ${of}`, async () => (await api.tools.state(of)) as StateData, { key: mark, intervalMs: 60_000 })
  const [just, setJust] = useState<{ of?: StateData; now?: StateData }>({}), data = just.now && just.of === feed.data ? just.now : feed.data
  const [typed, setTyped] = useState<Record<string, Typed>>({}), [adding, setAdding] = useState<{ key: string; text: string } | null>(null), [clearing, setClearing] = useState(false), [most, setMost] = useState(PAGE)
  const dirty = Object.keys(typed).length > 0 || !!(adding?.key || adding?.text)
  useEffect(() => { typing(dirty); return () => typing(false) }, [dirty, typing])
  const change = async (body: Change) => { const now = (await api.tools.setState(of, body)) as StateData; setJust({ of: feed.data, now }); feed.refresh() }
  const type = (key: string, to: Typed | null) => setTyped(({ [key]: _, ...rest }) => (to ? { ...rest, [key]: to } : rest))
  const remove = async (e: Entry, value: unknown) => {
    await change({ remove: [e.key] })
    type(e.key, null)
    toast(`Removed ${e.key}`, isExact(value) ? { action: { label: "Undo", run: () => void change({ set: { [e.key]: value } }).catch((x) => toast(`Not brought back: ${errorText(x)}`, { tone: "err" })) } } : undefined)
  }
  // what is being typed stays, also when a run took its entry away
  const rows: Entry[] = data ? [...data.entries, ...Object.keys(typed).filter((k) => !data.entries.some((e) => e.key === k)).map((key) => ({ key, bytes: 0, at: 0 }))] : []
  // what is being typed is never hidden
  const find = useFind(`state ${of}`, of === ALL), found = rows.filter((e) => typed[e.key] || find.hit([e.key, JSON.stringify(e.value)])), many = rows.length > 10 || find.on
  return (
    <Panel title={title} note={data?.entries.length ? `${data.entries.length === 1 ? "1 entry" : `${int(data.entries.length)} entries`}, ${size(data.bytes)} of ${bytes(data.max_bytes)}` : undefined}
      actions={data ? <>
        {adding ? null : <Button size="sm" onClick={() => setAdding({ key: "", text: "" })}><IconPlus />Add entry</Button>}
        {data.entries.length && !find.on ? <Button size="sm" variant="ghost" onClick={() => setClearing(true)}><IconEraser />Clear all</Button> : null}
      </> : undefined}>
      {children}
      {feed.error ? <div className="mb-3"><ErrorNote action={<Button size="sm" onClick={feed.refresh}>Try again</Button>}>{data ? "This is the last reading." : "The state did not load:"} {errorText(feed.error)}</ErrorNote></div> : null}
      {adding && data ? <Add value={adding} set={setAdding} taken={(k) => data.entries.some((e) => e.key === k)} save={async (key, value) => { await change({ set: { [key]: value } }); setAdding(null) }} /> : null}
      {many ? <ListSearch find={find} label="Search entries" shown={found.length} of={rows.length} className="mb-3" /> : null}
      {!data ? feed.error ? null : <div aria-busy="true" className="grid gap-2"><Skeleton className="h-11" /><Skeleton className="h-11" /></div>
        : !rows.length ? <p className="text-sm text-pretty text-fg-3">{empty}</p>
        : !found.length ? <NothingFound find={find} what="entry">Keys and values are searched.</NothingFound>
        : <ul aria-label={title} className="divide-y divide-line">{found.slice(0, most).map((e) => <li key={e.key}><Row of={of} e={e} typed={typed[e.key]} type={(to) => type(e.key, to)} save={async (value) => { await change({ set: { [e.key]: value } }); type(e.key, null) }} remove={(value) => remove(e, value)} /></li>)}</ul>}
      {found.length > most ? <Button size="sm" className="mt-2" onClick={() => setMost(most + PAGE)}>Show more, {int(found.length - most)} are left</Button> : null}
      {data ? <p className="mt-3 text-sm text-pretty text-fg-3">One for all aliases and chats. Anyone who can open this page can read it: no passwords or keys.</p> : null}
      <Confirm open={clearing} onOpenChange={setClearing} title={of === ALL ? "Clear the shared state?" : "Clear the state of this tool?"} action="Clear all" onConfirm={async () => { await change({ clear: true }); toast("The state is empty") }}
        description={`Everything in it goes${of === ALL ? ", for every tool" : ""}. It cannot be brought back.`} />
    </Panel>
  )
}

/** Runs one change at a time, and says why it failed. */
function useAct() {
  const [busy, setBusy] = useState(false), [failed, setFailed] = useState("")
  const act = async (what: () => Promise<unknown>) => { setBusy(true); setFailed(""); try { await what() } catch (e) { setFailed(errorText(e)) } finally { setBusy(false) } }
  return { busy, failed, setFailed, act }
}

function Add({ value, set, taken, save }: { value: { key: string; text: string }; set(v: { key: string; text: string } | null): void; taken(key: string): boolean; save(key: string, value: unknown): Promise<unknown> }) {
  const [wrong, setWrong] = useState<{ key?: string; text?: string }>({}), { busy, failed, act } = useAct()
  const edit = (to: Partial<typeof value>) => { set({ ...value, ...to }); setWrong({}) }
  return (
    <form noValidate className="mb-3 flex flex-col gap-3 border-b border-line pb-4" onSubmit={(ev) => {
      ev.preventDefault()
      const got = jsonOf(value.text), key = !value.key ? "Needed" : taken(value.key) ? "There is an entry with this key already." : undefined, text = "why" in got ? got.why : undefined
      setWrong({ key, text })
      if (!key && "value" in got && !busy) void act(() => save(value.key, got.value))
    }}>
      <Field label="Key" error={wrong.key}>{(c) => <Input {...c} autoFocus maxLength={KEY_MAX} autoComplete="off" autoCapitalize="off" spellCheck={false} className="max-w-96 font-mono" value={value.key} onChange={(e) => edit({ key: e.target.value })} />}</Field>
      <Field label="Value" hint={'JSON: 12, true, "a text", ["a", "b"] or {"a": 1}'} error={wrong.text}>{(c) => <Textarea {...c} rows={1} spellCheck={false} className="field-sizing-content max-h-72 min-h-9 py-1.5 font-mono text-sm" value={value.text} onChange={(e) => edit({ text: e.target.value })} />}</Field>
      {failed ? <ErrorNote>Not added: {failed}</ErrorNote> : null}
      <div className="flex gap-2"><Button type="submit" size="sm" disabled={busy}>Add entry</Button><Button size="sm" variant="ghost" disabled={busy} onClick={() => set(null)}>Cancel</Button></div>
    </form>
  )
}

function Row({ of, e, typed, type, save, remove }: { of: string; e: Entry; typed?: Typed; type(to: Typed | null): void; save(value: unknown): Promise<unknown>; remove(value: unknown): Promise<unknown> }) {
  const now = useNow(), [open, setOpen] = useState(false), [whole, setWhole] = useState<{ at: number; value: unknown } | null>(null), { busy, failed, setFailed, act } = useAct()
  const gone = !e.at, asks = open && !!e.cut && whole?.at !== e.at
  useEffect(() => {
    if (!asks) return
    let left = false
    api.tools.state(of, e.key).then((r) => { const [one] = (r as StateData).entries; if (!left) setWhole({ at: e.at, value: one.value }) }, (x) => { if (!left) setFailed(errorText(x)) })
    return () => { left = true }
  }, [asks, of, e.key, e.at, setFailed])
  const loaded = gone || !e.cut || !!whole, value = e.cut ? whole?.value : e.value, shown = gone || !loaded ? "" : JSON.stringify(value, null, 2), text = typed?.text ?? shown, exact = !loaded || isExact(value)
  const late = typed && typed.at !== e.at ? gone ? "A run has removed it since. Saving puts it back." : "A run has changed it since. Saving replaces that." : ""
  return (
    <details open={open} onToggle={(ev) => setOpen(ev.currentTarget.open)} className="group">
      <summary className="flex min-h-11 list-none items-start gap-2 rounded-sm py-2.5 -outline-offset-2 hover:bg-hover [&::-webkit-details-marker]:hidden">
        <IconChevronRight aria-hidden="true" className="mt-0.5 size-4 shrink-0 text-fg-3 transition-transform group-open:rotate-90" />
        <span className="grid min-w-0 flex-1 gap-x-4 gap-y-0.5 sm:grid-cols-[minmax(0,14rem)_minmax(0,1fr)_auto]">
          <span className="font-mono text-sm [overflow-wrap:anywhere]">{e.key}</span>
          <span className="truncate font-mono text-sm text-fg-2 group-open:invisible max-sm:group-open:hidden">{gone ? "" : e.cut ? "a long value" : isExact(e.value) ? JSON.stringify(e.value) : "with a number too long to show exactly"}</span>
          <span className="num text-sm text-fg-3">{typed ? <span className="text-warn">Not saved</span> : gone ? "Removed" : `${size(e.bytes)}, ${ago(e.at, now)}`}</span>
        </span>
      </summary>
      <div className="flex flex-col gap-2 pt-1 pb-3 sm:pl-6">
        {loaded ? <Textarea aria-label={`Value of ${e.key}`} rows={1} spellCheck={false} readOnly={!exact || busy} className="field-sizing-content max-h-72 min-h-9 py-1.5 font-mono text-sm" value={text}
          onChange={(ev) => { setFailed(""); type(ev.target.value === shown && !gone ? null : { text: ev.target.value, at: typed?.at ?? e.at }) }} /> : failed ? null : <Skeleton className="h-24" />}
        {exact ? null : <p className="text-sm text-pretty text-warn">It holds a number too long for this page to show and save exactly. Here it can only be removed.</p>}
        {late ? <p className="text-sm text-pretty text-warn">{late}</p> : null}
        {failed ? <p role="alert" className="text-sm text-pretty text-err [overflow-wrap:anywhere]">{failed}</p> : null}
        <div className="flex flex-wrap items-center gap-2">
          <Button size="sm" disabled={busy || !typed} onClick={() => { const got = jsonOf(text); if ("why" in got) setFailed(got.why); else void act(() => save(got.value)) }}>Save value</Button>
          {typed ? <Button size="sm" variant="ghost" disabled={busy} onClick={() => { setFailed(""); type(null) }}>Discard</Button> : null}
          {gone ? null : <Button size="sm" variant="ghost" className="ml-auto text-err" disabled={busy || !loaded} onClick={() => void act(() => remove(value))}><IconTrash />Remove entry</Button>}
        </div>
      </div>
    </details>
  )
}

/** What makes the state of a tool worth reading again: another amount in it, or another run. */
export const markOf = (t: Tool): string => `${t.state?.keys} ${t.state?.bytes} ${t.rev} ${t.last?.at}`
export const example = <code className="font-mono text-fg-2">state["runs"] = state.get("runs", 0) + 1</code>

const Names = ({ tools }: { tools: Tool[] }) => tools.map((t, i) => <span key={t.name}>{i ? ", " : ""}<Link to={toolLink(t.name)} className="rounded-sm text-fg underline underline-offset-3">{t.label || t.name}</Link></span>)
/** The state that all tools share, and which of them use it. */
export function SharedView({ data }: { data: ToolsData | undefined }) {
  const [typing, setTyping] = useState(false), unsaved = useUnsaved(typing)
  const by = (how: Tool["shared"]) => (data?.tools ?? []).filter((t) => t.shared === how), write = by("write"), read = by("read")
  return (
    <>
      <StatePanel of={ALL} title="Shared state" typing={setTyping} mark={`${data?.shared?.keys} ${data?.shared?.bytes} ${Math.max(0, ...write.map((t) => t.last?.at ?? 0))}`} empty="Nothing in it yet.">
        <div className="mb-3 flex flex-col gap-1 text-fg-2">
          {write.length ? <p><Names tools={write} /> {write.length === 1 ? "reads and changes" : "read and change"} it.</p> : null}
          {read.length ? <p><Names tools={read} /> {read.length === 1 ? "reads" : "read"} it.</p> : null}
          {data && !write.length && !read.length ? <p className="text-pretty">No tool uses it. To let a tool use it, say so in the tool’s editor, under Code, Shared state.</p> : null}
        </div>
      </StatePanel>
      {unsaved.dialog}
    </>
  )
}
