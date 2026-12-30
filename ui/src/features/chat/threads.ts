// The conversations. Each is a chat store of its own, so one goes on working while another is open; the page and the quick chat show the same current one.
// The server keeps them (serve/chats.py). One without that, or that asks for a key first, leaves the browser's single conversation as it was (basalt.chat.v1).
import { useSyncExternalStore } from "react"

import { url } from "@/api/endpoints"
import { toast } from "@/components/ui/toast"
import { getChat, setChat, type ChatV1 } from "@/lib/storage"
import { chatStatus, orbState, type OrbState, type Status } from "./status"
import { createChat, kept, type Kept, type State } from "./store"
import { http, isObj, openNote } from "./tools"

export type Chat = ReturnType<typeof createChat>
/** A line of the list. `updated`: seconds; `open`: it runs in this page or was opened in it. */
export interface Row { id: string; title: string; updated: number; state: OrbState }
interface Doc { rev: number; title: string; updated: number; settings: object; messages: State["messages"]; /** With the end of the messages only: how many come before. */ before?: number }
interface Known { id: string; title: string; rev: number; updated: number }
interface Thread { id: string; rev: number; title: string; updated: number; chat: Chat; status: Status; last: Kept; /** The messages as the server has them at `rev`. */ stored: State["messages"]; dirty: boolean; saving: boolean; timer?: ReturnType<typeof setTimeout> }
export interface Threads { current: string; rows: Row[]; /** null: not known yet; false: this server keeps none. */ kept: boolean | null; /** What is not saved because the server did not answer. */ unsaved: boolean; opening: string | null }

const SAVE_MS = 400, AGAIN_MS = 5000, TITLE = 60
const IDLE: Status = { working: false, approval: false, failed: false, phase: "reading", done: false }
const newId = () => `c-${Array.from(crypto.getRandomValues(new Uint8Array(8)), (b) => b.toString(16).padStart(2, "0")).join("")}`
const now = () => Date.now() / 1000

export function titleOf(messages: State["messages"]): string {
  const asked = messages.find((m) => m.role === "user"), first = asked?.content.replace(/\s+/g, " ").trim() || asked?.files?.[0]?.name || ""
  return first.length > TITLE ? `${first.slice(0, TITLE).replace(/\s\S*$/, "")}…` : first || "New chat"
}

export function createThreads() {
  const live = new Map<string, Thread>(), listeners = new Set<() => void>()
  let parts = true        // the server takes the end of a chat alone; an older one says no once
  let viewers = 0, known: Known[] = [], state: Threads = { current: "", rows: [], kept: null, unsaved: false, opening: null }, loading: Promise<void> | null = null, wanted = ""

  const tell = () => { for (const f of listeners) f() }
  const here = () => live.get(state.current)!
  /** The list anew: what the server has, with what this page knows better. */
  function list(patch: Partial<Threads> = {}) {
    const next = { ...state, ...patch }, at = new Map<string, Row>(known.map((k) => [k.id, { id: k.id, title: k.title, updated: k.updated, state: "idle" }]))
    for (const t of live.values()) if (t.last.messages.length) at.set(t.id, { id: t.id, title: t.title, updated: t.updated, state: t.id === next.current && !t.status.working && !t.status.approval ? "idle" : orbState(t.status) })
    state = { ...next, rows: [...at.values()].sort((a, b) => b.updated - a.updated || a.id.localeCompare(b.id)) }
    tell()
  }
  /** The round button speaks for all of them: one that waits for the user comes first. */
  function report() {
    const all = [...live.values()].map((t) => t.status), working = here()?.status.working ? here().status : all.find((s) => s.working)
    chatStatus.set({ approval: all.some((s) => s.approval), working: !!working, phase: working?.phase ?? "reading", failed: all.some((s) => s.failed), done: all.some((s) => s.done) })
  }

  function add(id: string, start: Kept, rev = 0, updated = now(), stored: Thread["stored"] = [], before: number | null = null): Thread {
    const t = { id, rev, title: titleOf(start.messages), updated, status: IDLE, last: start, stored, dirty: false, saving: false } as Thread
    t.chat = createChat({
      start,
      before,
      save(k) {
        const said = k.messages !== t.last.messages, first = !t.last.messages.length
        t.last = k
        if (said) { t.updated = now(); if (first) t.title = titleOf(k.messages); list() }
        store(t)
      },
      status: { set(patch) { t.status = { ...t.status, ...patch }; if (viewers && t.id === state.current) seen(t); report(); list() } },
    })
    t.chat.subscribe(() => { if (t.id === state.current) tell() })
    live.set(id, t)
    return t
  }

  /** What the browser itself keeps: which one was open and how it was set, and all of it while no server does or answers. */
  // files are left out there: a browser keeps 5 MB
  const local = () => { const t = here(); setChat({ ...t.last, thread: t.id, messages: (state.kept && !state.unsaved) || t.chat.get().before !== null ? [] : (t.last.messages.map((m) => (m.files ? { ...m, files: m.files.map((a) => ({ ...a, url: "" })) } : m)) as unknown as ChatV1["messages"]) }) }
  function store(t: Thread) {
    if (t.id === state.current) local()
    if (!t.last.messages.length && !t.rev) return
    t.dirty = true
    if (state.kept) later(t, SAVE_MS)
  }
  function later(t: Thread, ms: number) {
    clearTimeout(t.timer)
    t.timer = setTimeout(() => void flush(t), ms)
  }
  async function flush(t: Thread) {
    if (t.saving || !t.dirty || live.get(t.id) !== t || t.chat.get().before !== null) return
    t.saving = true
    t.dirty = false
    const { messages, ...settings } = t.last
    // a message that changed is another object: what stands before the first such one, the server has
    let keep = 0
    while (parts && keep < messages.length && messages[keep] === t.stored[keep]) keep++
    const send = (keep: number) => http(url.chats.one(t.id), { rev: t.rev, title: t.title, settings, ...(keep ? { keep } : {}), messages: messages.slice(keep) }).catch(() => null)
    let r = await send(keep)
    if (keep && r?.status === 400 && isObj(r.data) && isObj(r.data.errors) && "body" in r.data.errors) { parts = false; r = await send(0) }
    t.saving = false
    if (live.get(t.id) !== t) return
    if (r?.ok && isObj(r.data)) {
      t.rev = Number(r.data.rev)
      t.stored = messages
      known = [{ id: t.id, title: t.title, rev: t.rev, updated: t.updated }, ...known.filter((k) => k.id !== t.id)]
      if (t.dirty) later(t, SAVE_MS)
    } else if (r?.status === 409) {
      // another page went on with it: nothing is lost, this one goes on as a conversation of its own
      const was = t.id
      live.delete(was)
      Object.assign(t, { id: newId(), rev: 0, stored: [], title: `${t.title} (this page)`, dirty: true })
      live.set(t.id, t)
      if (state.current === was) { state = { ...state, current: t.id }; local() }
      later(t, 0)
      void refresh()
    } else {
      t.dirty = true
      if (r && r.status >= 400 && r.status < 500 && r.status !== 401 && r.status !== 429) toast(`This chat cannot be saved: ${isObj(r.data) && isObj(r.data.error) ? String(r.data.error.message) : `HTTP ${r.status}`}`, { tone: "err" })
      else later(t, AGAIN_MS)
    }
    list({ unsaved: !r?.ok && r?.status !== 409 })
    local()
  }

  async function refresh() {
    const r = await http(url.chats.list()).catch(() => null)
    if (!r?.ok || !isObj(r.data)) { if (r?.status === 404) list({ kept: false }); return }
    if (r.data.available !== true) return list({ kept: false })
    known = (Array.isArray(r.data.chats) ? r.data.chats : []).filter(isObj).map((c) => ({ id: String(c.id), title: String(c.title), rev: Number(c.rev), updated: Number(c.updated) }))
    const first = state.kept !== true
    list({ kept: true })
    if (!first) return
    for (const t of live.values()) if (t.last.messages.length) store(t)      // the conversation of the browser moves to the server
    const last = getChat()?.thread
    local()
    if (wanted) { if (wanted !== state.current) await open(wanted) }
    else if (last && last !== state.current && !here().last.messages.length && known.some((k) => k.id === last)) await open(last)
  }

  /** What the user looks at needs no badge. */
  const seen = (t: Thread) => { t.status = { ...t.status, done: false, failed: false } }
  /** While a view of the open conversation is mounted. */
  function watch() {
    const away = chatStatus.watch()
    viewers++
    seen(here())
    report()
    list()
    return () => { viewers--; away(); report() }
  }

  function show(id: string) {
    const t = live.get(id)!
    seen(t)
    state = { ...state, current: id, opening: null }
    local()
    report()
    list()
  }
  async function open(id: string) {
    const t = live.get(id), k = known.find((x) => x.id === id)
    if (t && (!k || k.rev <= t.rev || t.status.working || t.dirty || t.saving)) return show(id)
    list({ opening: id })
    let r = await http(url.chats.last(id)).catch(() => null)
    if (r?.status === 404) r = await http(url.chats.one(id)).catch(() => null)       // or the server is an older one
    if (state.opening !== id) return                     // another was chosen meanwhile
    if (!r?.ok || !isObj(r.data)) {
      list({ opening: null })
      toast(r?.status === 404 ? "There is no such chat on this server. It may have been deleted" : "Could not open the chat", { tone: "err" })
      return void refresh()
    }
    live.delete(id)
    const doc = r.data as unknown as Doc, part = !!doc.before || doc.messages.some((m) => m.files?.some((f) => f.later))
    const now = add(id, part ? { ...read({ ...doc, messages: [] }), messages: doc.messages } : read(doc), doc.rev, doc.updated, doc.messages, part ? doc.before! : null)
    now.title = doc.title
    show(id)
    if (part) void rest(now)
  }
  const read = (doc: Doc) => kept({ ...doc.settings, messages: doc.messages } as unknown as Partial<ChatV1>)
  /** All of a chat of which only the end came. The messages that are shown stay the same objects. */
  async function rest(t: Thread) {
    const r = await http(url.chats.one(t.id)).catch(() => null)
    if (live.get(t.id) !== t) return
    if (!r?.ok || !isObj(r.data)) {
      if (r?.status !== 404) return void setTimeout(() => void rest(t), AGAIN_MS)
      live.delete(t.id)
      if (state.current === t.id) { const { messages: _, ...settings } = t.last; show(add(newId(), { ...settings, messages: [] }).id) }
      toast("There is no such chat on this server. It may have been deleted", { tone: "err" })
      return void refresh()
    }
    const doc = r.data as unknown as Doc, before = t.chat.get().before!
    if (doc.rev === t.rev) doc.messages = [...doc.messages.slice(0, before), ...t.stored.map((m, i) => (m.files ? Object.assign(m, { files: doc.messages[before + i].files }) : m))]
    const all = read(doc), now = t.dirty ? { ...t.last, messages: all.messages } : all
    Object.assign(t, { rev: doc.rev, title: doc.title, updated: doc.updated, stored: doc.messages, last: now })
    t.chat.fill(now)
    if (t.dirty) later(t, 0)
    list()
  }
  const load = () => (loading ??= refresh().finally(() => { loading = null }))
  /** Opens the one that an address names, also before the list is known: it then comes instead of the last one. */
  async function go(id: string) {
    if (state.kept !== null) return open(id)
    wanted = id
    await load()
    wanted = ""
  }
  /** An empty conversation, set like the current one. The others stay as they are, at work too. */
  function fresh() {
    if (!here().last.messages.length && !here().status.working) return
    const { messages: _, ...settings } = here().last
    show(add(newId(), { ...settings, messages: [] }).id)
  }
  /** Chooses the conversation for a question that comes from the open page: this one when it was about the same thing, else a new one. A reply about it that still runs gives way. */
  function choose() {
    const note = openNote(), about = (t: Thread) => t.chat.get().messages.findLast((m) => m.role === "user")?.meta?.open === note, busy = here().chat.get().busy
    for (const t of live.values()) if (t.chat.get().busy && about(t)) t.chat.stop()
    if (busy || !about(here())) fresh()
  }
  /** Asks for the page, which shows the answer itself. When it is over: what it said, and why it broke off, if it did. */
  async function ask(text: string): Promise<{ said: string; failed: string }> {
    choose()
    const mine = here()
    if (!mine.chat.get().work) mine.chat.setWork(true)       // it asks for work on the page
    await mine.chat.send(text, [])
    const { messages, notice } = mine.chat.get(), last = messages.at(-1)
    seen(mine)
    report()
    list()
    return { said: last?.role === "assistant" ? last.content : "", failed: notice?.text ?? "" }
  }
  async function remove(id: string) {
    const t = live.get(id)
    t?.chat.stop()
    clearTimeout(t?.timer)
    const r = state.kept && known.some((k) => k.id === id) ? await http(url.chats.one(id)).catch(() => null) : null
    const doc = (t?.chat.get().before === null ? t.last : null) ?? (r?.ok && isObj(r.data) ? kept({ ...(r.data.settings as object), messages: r.data.messages } as Partial<ChatV1>) : null)
    const title = t?.title ?? known.find((k) => k.id === id)?.title ?? "", updated = t?.updated ?? now()
    if (known.some((k) => k.id === id)) {
      const gone = await http(url.chats.remove(id), {}).catch(() => null)
      if (!gone?.ok && gone?.status !== 404) return void toast("Could not delete the chat", { tone: "err" })
    }
    known = known.filter((k) => k.id !== id)
    if (state.current === id) { live.delete(id); const { messages: _, ...settings } = doc ?? kept(null); show(add(newId(), { ...settings, messages: [] }).id) }
    live.delete(id)
    report()
    list()
    if (doc?.messages.length) toast(`Deleted “${title}”`, { action: { label: "Undo", run: () => { const back = add(id, doc, 0, updated); store(back); list() } } })
  }

  const start = kept(), id = getChat()?.thread
  const first = add(start.messages.length && id ? id : newId(), start)
  state = { ...state, current: first.id }
  if (typeof window !== "undefined") window.addEventListener("beforeunload", (e) => { if ([...live.values()].some((t) => t.status.working || (state.kept && (t.dirty || t.saving)))) e.preventDefault() })

  return {
    get: () => state,
    chat: () => here().chat,
    subscribe(f: () => void) { listeners.add(f); return () => { listeners.delete(f) } },
    status: () => here().status,
    /** The list from the server; asked again whenever it is shown. */
    load, go, open, fresh, choose, ask, remove, watch,
  }
}

export const threads = createThreads()
/** The conversation that is open. */
export const chat = (): Chat => threads.chat()
export const useThreads = <T,>(select: (t: Threads) => T): T => useSyncExternalStore(threads.subscribe, () => select(threads.get()))
/** One slice of the open conversation; a component re-renders only when its slice changes. */
export const useChat = <T,>(select: (state: State) => T): T => useSyncExternalStore(threads.subscribe, () => select(chat().get()))
export const useOrb = (): OrbState => useSyncExternalStore(threads.subscribe, () => orbState(threads.status()))
