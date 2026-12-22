/**
 * useNotesTab — the Notes tab's state machine, ported from serve/web/notes.js
 * boot(): hash routing (#notes/<cat>/<n>), the feed loaders with their
 * generation guards, the stamp poll (3 s, 2 s during a dream) that refetches
 * only when the stamp moves, search with its 300 ms debounce, the persisted
 * sort, the editor dirty gate, the changed-elsewhere reload, the inbox
 * actions, the dream drawer writes and the keyboard cascade.
 *
 * The vanilla S object becomes one state record; `patch()` merges it and keeps
 * the read mirror (sRef) in sync so async handlers and event listeners see the
 * same values the vanilla closures saw. Loads keep the vanilla `want`/`gen`
 * guards: a response that lands after its selection changed is dropped.
 */
import { useCallback, useEffect, useId, useMemo, useRef, useState, type RefObject } from "react"
import { useLocation, useNavigate } from "react-router"

import { ApiError, type Api } from "@/api/client"
import type {
  DreamRun,
  InboxItem,
  NoteDetail,
  NotesBatch,
  NotesGlobal,
  NotesListResponse,
  NotesOverview,
  NoteSummary,
} from "@/api/types"
import { useMediaQuery } from "@/lib/useMediaQuery"
import { usePoll } from "@/lib/usePoll"
import { getNotesSort, setNotesSort } from "@/lib/storage"
import { t } from "@/lib/strings"
import { useShellState } from "@/shell/shellState"

import {
  PAGE,
  SEARCH_MAX,
  groupResults,
  keyAction,
  moveSel,
  noteNum,
  parseRoute,
  railOrder,
  routeHash,
  splitResults,
  type NoteFields,
  type NoteSort,
  type KeyContext,
} from "./notesModel"

export interface NotesMsg {
  text: string
  bad?: boolean
}

/** The editor's read fields (shared with NoteEditor). */
export type EditorFields = NoteFields

export interface NotesToast {
  label?: string
  text?: string
  batch?: string
}

interface NotesState {
  cat: string
  sel: number | null
  q: string
  sort: NoteSort
  offset: number
  ov: NotesOverview | null
  missing: boolean
  status: string | null
  list: NotesListResponse | null
  listCat: string
  listQ: string
  inbox: InboxItem[]
  inboxTotal: number
  note: NoteDetail | null
  glob: NotesGlobal | null
  runs: DreamRun[]
  editing: "new" | "edit" | null
  dirty: boolean
  staleNote: boolean
  dreamActive: boolean
  routed: boolean
  drawerOpen: boolean
  drawerMsg: NotesMsg | null
  detailMsg: NotesMsg | null
  editorMsg: NotesMsg | null
  toast: NotesToast | null
}

function initialState(): NotesState {
  return {
    cat: "",
    sel: null,
    q: "",
    sort: getNotesSort() ?? "updated",
    offset: 0,
    ov: null,
    missing: false,
    status: null,
    list: null,
    listCat: "",
    listQ: "",
    inbox: [],
    inboxTotal: 0,
    note: null,
    glob: null,
    runs: [],
    editing: null,
    dirty: false,
    staleNote: false,
    dreamActive: false,
    routed: false,
    drawerOpen: false,
    drawerMsg: null,
    detailMsg: null,
    editorMsg: null,
    toast: null,
  }
}

const errText = (e: unknown): string => {
  if (e instanceof ApiError) {
    const d = e.data as { error?: { message?: string } | string; skipped?: string } | null
    if (d && typeof d === "object" && typeof d.skipped === "string" && d.skipped) return d.skipped
    return e.message
  }
  return e instanceof Error ? e.message : String(e)
}

const defaultCatOf = (ov: NotesOverview | null): string => {
  const cats = (ov?.stats?.categories ?? [])
    .map((c) => c.slug)
    .filter((s): s is string => !!s)
  return cats.includes("global") ? "global" : (cats[0] ?? "all")
}

/** The j/k order of the rows on screen (vanilla S.ids). */
export function idsOf(s: NotesState): (number | null)[] {
  if (s.cat === "inbox" && !s.q) return s.inbox.map((n) => noteNum(n.id))
  if (!s.list) return []
  if (s.listQ) {
    const sp = splitResults(s.list.notes, s.listQ)
    return [
      ...groupResults(sp.literal, railOrder(s.ov)).flatMap((g) => g.rows),
      ...sp.related,
    ].map((n) => n.note ?? null)
  }
  return (s.list.notes ?? []).map((n) => n.note ?? null)
}

export interface NotesTab {
  state: NotesState
  qInput: string
  setQInput(v: string): void
  searchRef: RefObject<HTMLInputElement | null>
  narrow: boolean
  cat: string
  sel: number | null
  inboxItem: InboxItem | null
  ids: (number | null)[]

  nav(cat: string, id: number | string | null, replace?: boolean): void
  pickNote(row: NoteSummary): void
  pickInbox(item: InboxItem): void
  gotoPage(offset: number): void
  onSortChange(v: string): void
  clearSearch(): void

  startEdit(): void
  newNote(): void
  cancelEdit(): void
  save(f: EditorFields): void
  editorDirty(): void
  /** The open editor's imperative handle (Ctrl/Cmd+Enter save, `e`/`n` focus). */
  editorRef: RefObject<{ save(): void; focus(): void } | null>

  del(why: string): void
  restore(): void
  revert(rev: number): void
  openNote(id: number): void
  reloadStale(): void

  inboxRestore(): void
  inboxDismiss(): void

  openDrawer(): void
  closeDrawer(): void
  dreamRun(): void
  dreamCancel(): void
  undoRun(run: string): void
  loadBatch(run: string): Promise<NotesBatch>

  confirmAction: (() => void) | null
  confirmKeep(): void
  confirmDrop(): void

  toastUndo(): void
  clearToast(): void

  refresh(): void
}

export function useNotesTab(api: Api): NotesTab {
  const location = useLocation()
  const navigate = useNavigate()
  const { counts, setCounts } = useShellState()
  const narrow = useMediaQuery("(max-width: 860px)")

  const [state, setState] = useState<NotesState>(initialState)
  const [qInput, setQInputState] = useState("")
  const [confirmAction, setConfirmAction] = useState<(() => void) | null>(null)
  const sRef = useRef(state)
  /** The hash the last nav/newNote asked for, so applyRoute can tell a pending
   *  hash change from a real one while the editor owns the detail pane
   *  (vanilla sets the hash synchronously in nav(); React Router commits it later). */
  const navTargetRef = useRef<string | null>(null)
  const narrowRef = useRef(narrow)
  const locRef = useRef(location)
  locRef.current = location
  const confirmRef = useRef<(() => void) | null>(null)
  const searchRef = useRef<HTMLInputElement | null>(null)
  const editorRef = useRef<{ save(): void; focus(): void } | null>(null)
  const qTimer = useRef<ReturnType<typeof setTimeout> | null>(null)
  const noteGen = useRef(0)
  const listGen = useRef(0)
  const inboxGen = useRef(0)
  const stampRef = useRef<number | null>(null)
  const dreamRef = useRef(false)
  const gsigRef = useRef<string | null>(null)
  const pollId = useId()

  narrowRef.current = narrow

  const patch = useCallback((p: Partial<NotesState>) => {
    sRef.current = { ...sRef.current, ...p }
    setState(sRef.current)
  }, [])

  /* ---- the tab badge (vanilla #tab-count-notes) ---- */
  const live = state.ov?.stats?.live
  useEffect(() => {
    if (typeof live !== "number") return
    if (counts.notes === live) return
    setCounts({ ...counts, notes: live })
  }, [live, counts, setCounts])

  /* ---- loads ---- */

  const loadOverview = useCallback(async () => {
    try {
      const data = await api.notes.overview()
      const was = dreamRef.current
      const active = !!(data.dream && data.dream.active)
      dreamRef.current = active
      patch({ ov: data, missing: false, status: null, dreamActive: active })
      if (!sRef.current.routed) {
        patch({ routed: true })
        applyRoute()
        void loadDreamLog()
      }
      if (was && !active) reloadAll(true)
      const g = data.global
      if (g && String(g.rev) !== gsigRef.current && sRef.current.cat === "global") void loadGlobal()
    } catch (e) {
      if (e instanceof ApiError && e.status === 404) {
        patch({ missing: true, status: null })
        return
      }
      patch({ status: t("notes.offline", { message: errText(e) }) })
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [api, patch])

  const loadGlobal = useCallback(async () => {
    try {
      const g = await api.notes.global()
      gsigRef.current = g.rev == null ? null : String(g.rev)
      patch({ glob: g })
    } catch {
      /* the overview poll reports */
    }
  }, [api, patch])

  const loadList = useCallback(async (): Promise<void> => {
    const s = sRef.current
    if (s.cat === "inbox" && !s.q) return loadInbox()
    const want = `${s.cat}|${s.q}`
    const gen = ++listGen.current
    try {
      const data: NotesListResponse = s.q
        ? await api.notes.list({ limit: SEARCH_MAX, offset: 0, q: s.q })
        : await api.notes.list({
            limit: PAGE,
            offset: s.offset,
            deleted: s.cat === "deleted" ? true : undefined,
            sort: s.sort,
            category: s.cat && s.cat !== "all" && s.cat !== "deleted" ? s.cat : undefined,
          })
      if (gen !== listGen.current || want !== `${sRef.current.cat}|${sRef.current.q}`) return
      patch({ list: data, listQ: s.q, listCat: s.cat })
      autoOpen()
    } catch (e) {
      if (!(e instanceof ApiError) || e.status !== 404) patch({ status: errText(e) })
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [api, patch])

  const loadInbox = useCallback(async (): Promise<void> => {
    const s = sRef.current
    const gen = ++inboxGen.current
    try {
      const d = await api.notes.inbox({ limit: PAGE, offset: s.offset })
      if (gen !== inboxGen.current) return
      const items = d.items ?? []
      patch({
        inbox: items,
        inboxTotal: typeof d.total === "number" ? d.total : items.length,
        listQ: "",
        listCat: s.cat,
      })
      autoOpen()
    } catch (e) {
      if (!(e instanceof ApiError) || e.status !== 404) patch({ status: errText(e) })
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [api, patch])

  const loadDreamLog = useCallback(async () => {
    try {
      const d = await api.notes.dream.log({ limit: 20 })
      patch({ runs: d.runs ?? [] })
    } catch {
      /* the overview poll reports */
    }
  }, [api, patch])

  const openNote = useCallback(
    async (id: number) => {
      const gen = ++noteGen.current
      try {
        const n = await api.notes.get(String(id))
        if (gen !== noteGen.current) return
        patch({ note: n, dirty: false, editing: null, staleNote: false })
        if (narrowRef.current && typeof window !== "undefined") window.scrollTo(0, 0)
      } catch (e) {
        if (gen !== noteGen.current) return
        patch({ note: null, toast: { text: errText(e) } })
      }
    },
    [api, patch],
  )

  const openItem = useCallback(
    (id: number) => {
      const s = sRef.current
      if (s.cat === "inbox" && !s.q) return // the inbox item is derived from the loaded listing
      void openNote(id)
    },
    [openNote],
  )

  /** The open note changed under the user: reload it, or say so when the form is dirty. */
  const refreshDetail = useCallback(async () => {
    const s = sRef.current
    const n = s.note
    if (!n || n.note == null || s.sel !== n.note) return
    const gen = noteGen.current
    try {
      const cur = await api.notes.get(String(n.note))
      if (gen !== noteGen.current) return
      if (cur.revs === n.revs && cur.updated === n.updated && cur.deleted === n.deleted) return
      if (sRef.current.dirty) patch({ staleNote: true })
      else patch({ note: cur })
    } catch {
      /* the stamp poll reports */
    }
  }, [api, patch])

  function reloadAll(withNote = false) {
    void loadOverview()
    void loadList()
    void loadDreamLog()
    if (sRef.current.cat === "global") void loadGlobal()
    if (withNote && sRef.current.sel != null) void refreshDetail()
  }

  /* ---- routing (vanilla applyRoute / autoOpen / nav) ---- */

  function autoOpen() {
    const s = sRef.current
    if (s.sel != null || s.editing || s.q || s.missing || narrowRef.current) return
    if (parseRoute(locRef.current.hash).id != null) return
    if (s.cat === "inbox") {
      const first = s.inbox[0]
      if (first) nav("inbox", noteNum(first.id), true)
      return
    }
    if (!s.list || s.listCat !== s.cat || s.listQ) return
    const first = (s.list.notes ?? [])[0]
    if (first) nav(s.cat, first.note ?? null, true)
  }

  function applyRoute() {
    const r = parseRoute(locRef.current.hash)
    const s0 = sRef.current
    const cat0 = r.cat || defaultCatOf(s0.ov)
    const changed = !s0.routed
    if (cat0 !== s0.cat) {
      patch({ cat: cat0, offset: 0, glob: null, toast: null, staleNote: false })
      void loadList()
      if (cat0 === "global") void loadGlobal()
    }
    const cur = sRef.current
    const settled = navTargetRef.current == null || locRef.current.hash === navTargetRef.current
    if (changed || r.id !== cur.sel || (r.id == null && cur.editing == null && cur.note)) {
      // While the editor is open and a nav hash has not committed yet, the hash is
      // stale: keep the editor instead of yanking the selection back to it.
      if (cur.editing != null && !settled) return
      patch({ sel: r.id, note: null, editing: null, dirty: false, staleNote: false })
      if (r.id != null) openItem(r.id)
    }
    autoOpen()
  }

  function doNav(cat0: string, id: number | string | null, replace: boolean) {
    const h = routeHash(cat0, id)
    navTargetRef.current = h
    if (locRef.current.hash !== h) {
      navigate({ pathname: "/notes", hash: h }, { replace })
    } else {
      applyRoute()
    }
  }

  const nav = useCallback(
    (cat0: string, id: number | string | null, replace = false) => {
      const s = sRef.current
      if (s.dirty && s.editing) {
        askConfirm(() => doNav(cat0, id, replace))
        return
      }
      doNav(cat0, id, replace)
    },
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [],
  )

  /** The route effect: hash changes re-apply, and every feed landing re-runs autoOpen. */
  useEffect(() => {
    if (!sRef.current.routed) return
    applyRoute()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [location.hash, location.key, state.routed, state.list, state.inbox, state.note, state.ov, state.missing, state.cat, state.sel])

  /* ---- the stamp poll: 3 s, 2 s during a dream; refetch only when it moves ---- */

  const stampPoll = usePoll(`notes-stamp-${pollId}`, () => api.notes.stamp(), {
    intervalMs: () => (dreamRef.current ? 2000 : 3000),
    active: !state.missing,
  })

  useEffect(() => {
    if (stampPoll.error) {
      if (stampPoll.error instanceof ApiError && stampPoll.error.status === 404) void loadOverview()
      else patch({ status: t("notes.offline", { message: errText(stampPoll.error) }) })
      return
    }
    const st = stampPoll.data
    if (!st) return
    const was = dreamRef.current
    const active = !!st.dream_active
    dreamRef.current = active
    patch({ dreamActive: active })
    const stamp = typeof st.stamp === "number" ? st.stamp : null
    if (stamp !== stampRef.current || active !== was) {
      const first = stampRef.current === null
      stampRef.current = stamp
      void loadOverview()
      if (!first) {
        void loadList()
        if (sRef.current.cat === "global") void loadGlobal()
        void loadDreamLog()
        void refreshDetail()
      }
    } else if (active) {
      void loadOverview()
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [stampPoll.data, stampPoll.error])

  /** A tab that mounts hidden still loads once (vanilla start()). */
  useEffect(() => {
    if (typeof document !== "undefined" && document.hidden) void loadOverview()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  /* ---- search / sort ---- */

  const setQInput = useCallback((v: string) => {
    setQInputState(v)
    if (qTimer.current) clearTimeout(qTimer.current)
    qTimer.current = setTimeout(() => {
      const trimmed = v.trim()
      if (trimmed === sRef.current.q) return
      patch({ q: trimmed, offset: 0 })
      void loadList()
    }, 300)
  }, [patch, loadList])

  const clearSearch = useCallback(() => {
    if (qTimer.current) clearTimeout(qTimer.current)
    setQInputState("")
    searchRef.current?.blur()
    if (sRef.current.q) {
      patch({ q: "", offset: 0 })
      void loadList()
    }
  }, [patch, loadList])

  const onSortChange = useCallback(
    (v: string) => {
      if (!(SORT_VALUES as readonly string[]).includes(v)) return
      const sort = v as NoteSort
      setNotesSort(sort)
      patch({ sort, offset: 0 })
      void loadList()
    },
    [patch, loadList],
  )

  /* ---- keyboard (vanilla onKey + keyAction) ---- */

  const step = useCallback(
    (delta: number) => {
      const s = sRef.current
      const id = moveSel(idsOf(s), s.sel, delta)
      if (id != null && id !== s.sel) {
        const row = (s.list?.notes ?? []).find((n) => n.note === id)
        nav(s.q && row && row.category ? row.category : s.cat, id, true)
      }
    },
    [nav],
  )

  useEffect(() => {
    const onKey = (ev: KeyboardEvent) => {
      if (confirmRef.current) return // the modal confirm owns the keyboard
      const s = sRef.current
      const a = typeof document !== "undefined" ? document.activeElement : null
      const tag = a?.tagName
      const ctx: KeyContext = {
        tab: "notes",
        drawer: s.drawerOpen,
        typing:
          tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || (a as HTMLElement | null)?.isContentEditable === true,
        chat: !!(a && typeof a.closest === "function" && a.closest(".bxc")),
        editing: s.editing != null,
        q: s.q,
        searchFocus: a === searchRef.current,
        canEdit: !!s.note && !s.note.deleted && s.cat !== "inbox",
        narrow: narrowRef.current,
        open: s.sel != null || s.editing != null,
      }
      const act = keyAction(ev, ctx)
      if (!act) return
      ev.preventDefault()
      if (act === "focus-search") {
        searchRef.current?.focus()
        searchRef.current?.select?.()
      } else if (act === "next") step(1)
      else if (act === "prev") step(-1)
      else if (act === "edit") startEdit()
      else if (act === "new") newNote()
      else if (act === "save") editorRef.current?.save()
      else if (act === "close-drawer") patch({ drawerOpen: false })
      else if (act === "cancel-edit") cancelEdit()
      else if (act === "clear-search") clearSearch()
      else if (act === "back") nav(sRef.current.cat, null)
    }
    document.addEventListener("keydown", onKey)
    return () => document.removeEventListener("keydown", onKey)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [step, clearSearch, nav, patch])

  /* ---- editor ---- */

  function startEdit() {
    patch({ editing: "edit", dirty: false })
  }

  function doNewNote() {
    const h = routeHash(sRef.current.cat, null)
    navTargetRef.current = h
    patch({ editing: "new", dirty: false, sel: null, note: null, staleNote: false })
    if (locRef.current.hash !== h) navigate({ pathname: "/notes", hash: h }, { replace: true })
  }

  function newNote() {
    const s = sRef.current
    if (s.dirty && s.editing) {
      askConfirm(doNewNote)
      return
    }
    doNewNote()
  }

  function doCancelEdit() {
    const s = sRef.current
    patch({ editing: null, dirty: false })
    if (s.editing === "new") {
      patch({ note: null })
      nav(s.cat, null, true)
    }
  }

  function cancelEdit() {
    if (sRef.current.dirty) {
      askConfirm(doCancelEdit)
      return
    }
    doCancelEdit()
  }

  function save(f: EditorFields) {
    void (async () => {
      const s = sRef.current
      if (s.editing === "new") {
        const body: Record<string, unknown> = { category: f.category, text: f.text, kind: f.kind }
        if (f.title) body.title = f.title
        try {
          const r = await api.notes.create(body)
          const res = r.result ?? {}
          if (res.error) {
            patch({ editorMsg: { text: String(res.error), bad: true } })
            return
          }
          patch({ editing: null, dirty: false, editorMsg: null })
          showToast(`Saved ${res.id ?? ""}`, r.batch)
          reloadAll()
          if (res.id) nav(String(res.id).split("#")[0], noteNum(res.id))
        } catch (e) {
          patch({ editorMsg: { text: errText(e), bad: true } })
        }
        return
      }
      const n = s.note
      if (!n || n.id == null) return
      const body: Record<string, unknown> = { id: n.id }
      let changed = false
      for (const k of ["title", "text", "kind", "category"] as const) {
        if (f[k] !== (n[k] as string | null | undefined)) {
          body[k] = f[k]
          changed = true
        }
      }
      if (!changed) {
        patch({ editorMsg: { text: t("notes.nothingChanged") } })
        return
      }
      try {
        const r = await api.notes.edit(body)
        const bad = (r.results ?? []).find((x) => x && x.error)
        if (bad) {
          patch({ editorMsg: { text: String(bad.error), bad: true } })
          return
        }
        patch({ editing: null, dirty: false, editorMsg: null })
        showToast(`Saved ${n.id}`, r.batch)
        reloadAll()
        await openNote(n.note ?? 0)
        const cur = sRef.current.note
        if (cur && cur.category && sRef.current.cat !== "all" && sRef.current.cat !== "deleted" && cur.category !== sRef.current.cat) {
          nav(cur.category, cur.note ?? null, true)
        }
      } catch (e) {
        patch({ editorMsg: { text: errText(e), bad: true } })
      }
    })()
  }

  /* ---- note writes ---- */

  function del(why: string) {
    void (async () => {
      const n = sRef.current.note
      if (!n || n.id == null) return
      try {
        const r = await api.notes.delete({ id: n.id, why: why || "deleted in the notes page" })
        const res = r.result ?? {}
        if (res.error) {
          patch({ detailMsg: { text: String(res.error), bad: true } })
          return
        }
        patch({ detailMsg: null })
        showToast(t("notes.deletedToast"), r.batch)
        reloadAll()
        void openNote(n.note ?? 0)
      } catch (e) {
        patch({ detailMsg: { text: errText(e), bad: true } })
      }
    })()
  }

  function restore() {
    void (async () => {
      const n = sRef.current.note
      if (!n || n.id == null) return
      try {
        const r = await api.notes.restore({ id: n.id })
        const res = r.result ?? {}
        if (res.error) {
          patch({ detailMsg: { text: String(res.error), bad: true } })
          return
        }
        patch({ detailMsg: null })
        showToast(t("notes.restoredToast"), r.batch)
        reloadAll()
        void openNote(n.note ?? 0)
      } catch (e) {
        patch({ detailMsg: { text: errText(e), bad: true } })
      }
    })()
  }

  function revert(rev: number) {
    void (async () => {
      try {
        const r = await api.notes.revert({ rev })
        const res = r.result ?? {}
        if (res.error) {
          patch({ toast: { text: String(res.error) } })
          return
        }
        showToast(t("notes.revertedToast", { n: rev }), r.batch)
        reloadAll()
        const n = sRef.current.note
        if (n) void openNote(n.note ?? 0)
      } catch (e) {
        patch({ toast: { text: errText(e) } })
      }
    })()
  }

  /* ---- inbox writes ---- */

  function inboxRestore() {
    void (async () => {
      const item = inboxItemOf(sRef.current)
      if (!item || !item.id) return
      try {
        const r = await api.notes.inboxRestore({ id: item.id })
        const res = r.result ?? {}
        if (res.error) {
          patch({ detailMsg: { text: String(res.error), bad: true } })
          return
        }
        patch({ detailMsg: null })
        showToast(t("notes.restoredNote", { note: String(res.note ?? item.id) }), r.batch)
        reloadAll()
      } catch (e) {
        patch({ detailMsg: { text: errText(e), bad: true } })
      }
    })()
  }

  function inboxDismiss() {
    void (async () => {
      const item = inboxItemOf(sRef.current)
      if (!item || !item.id) return
      try {
        const r = await api.notes.inboxDismiss({ id: item.id })
        const res = r.result ?? {}
        if (res.error) {
          patch({ detailMsg: { text: String(res.error), bad: true } })
          return
        }
        patch({ detailMsg: null })
        reloadAll()
      } catch (e) {
        patch({ detailMsg: { text: errText(e), bad: true } })
      }
    })()
  }

  /* ---- dream drawer ---- */

  function openDrawer() {
    if (!sRef.current.ov?.dream) return
    patch({ drawerOpen: true, drawerMsg: null })
    void loadDreamLog()
  }

  function dreamRun() {
    void (async () => {
      try {
        const r = await api.notes.dream.run({})
        patch({ drawerMsg: { text: r.started ? t("notes.dreamStarted") : t("notes.dreamNotStarted", { why: r.skipped ?? "" }) } })
      } catch (e) {
        patch({ drawerMsg: { text: t("notes.dreamNotStarted", { why: errText(e) }), bad: true } })
      }
      void loadOverview()
    })()
  }

  function dreamCancel() {
    void (async () => {
      try {
        const r = await api.notes.dream.cancel()
        patch({ drawerMsg: { text: r.cancelled ? t("notes.cancelling") : t("notes.nothingToCancel") } })
      } catch (e) {
        patch({ drawerMsg: { text: errText(e), bad: true } })
      }
      void loadOverview()
    })()
  }

  function undoRun(run: string) {
    void (async () => {
      try {
        const r = await api.notes.undo({ batch: run })
        patch({ toast: { text: t("notes.undone", { n: r.reverted ?? 0 }) } })
        reloadAll(true)
      } catch (e) {
        patch({ toast: { text: t("notes.undoFailed", { error: errText(e) }) } })
      }
    })()
  }

  const loadBatch = useCallback((run: string) => api.notes.batch(run), [api])

  /* ---- toast / confirm ---- */

  function showToast(label: string, batch?: string) {
    patch({ toast: { label, batch } })
  }

  function toastUndo() {
    void (async () => {
      const batch = sRef.current.toast?.batch
      if (!batch) return
      try {
        const r = await api.notes.undo({ batch })
        patch({ toast: { text: t("notes.undone", { n: r.reverted ?? 0 }) } })
        reloadAll(true)
      } catch (e) {
        patch({ toast: { text: t("notes.undoFailed", { error: errText(e) }) } })
      }
    })()
  }

  function askConfirm(fn: () => void) {
    confirmRef.current = fn
    setConfirmAction(() => fn)
  }

  function confirmKeep() {
    confirmRef.current = null
    setConfirmAction(null)
  }

  /* ---- derived ---- */

  const pickNote = useCallback(
    (row: NoteSummary) => {
      const s = sRef.current
      // a search row opens in its own category; inside a category the row keeps it
      nav(s.listQ && row.category ? row.category : s.cat, row.note ?? null)
    },
    [nav],
  )

  const pickInbox = useCallback((item: InboxItem) => nav("inbox", noteNum(item.id)), [nav])

  const gotoPage = useCallback(
    (offset: number) => {
      patch({ offset })
      void loadList()
    },
    [patch, loadList],
  )

  const ids = useMemo(() => idsOf(state), [state])

  const inboxItem = useMemo(
    () => (state.cat === "inbox" && !state.q ? inboxItemOf(state) : null),
    [state.cat, state.q, state.inbox, state.sel],
  )

  return {
    state,
    qInput,
    setQInput,
    searchRef,
    narrow,
    cat: state.cat || (state.routed ? defaultCatOf(state.ov) : ""),
    sel: state.sel,
    inboxItem,
    ids,

    nav,
    pickNote,
    pickInbox,
    gotoPage,
    onSortChange,
    clearSearch,

    startEdit,
    newNote,
    cancelEdit,
    save,
    editorDirty: () => patch({ dirty: true }),
    editorRef,

    del,
    restore,
    revert,
    openNote: (id: number) => void openNote(id),
    reloadStale: () => {
      const n = sRef.current.note
      if (n) void openNote(n.note ?? 0)
    },

    inboxRestore,
    inboxDismiss,

    openDrawer,
    closeDrawer: () => patch({ drawerOpen: false }),
    dreamRun,
    dreamCancel,
    undoRun,
    loadBatch,

    confirmAction,
    confirmKeep,
    confirmDrop: confirmKeep,

    toastUndo,
    clearToast: () => patch({ toast: null }),

    refresh: () => reloadAll(false),
  }
}

function inboxItemOf(s: NotesState): InboxItem | null {
  if (s.sel == null) return null
  return s.inbox.find((n) => noteNum(n.id) === s.sel) ?? null
}

/* keyAction is imported above; the controller only maps action names. */

const SORT_VALUES = ["updated", "hits", "created"] as const