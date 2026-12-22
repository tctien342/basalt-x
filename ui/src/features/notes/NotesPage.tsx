/**
 * NotesPage — the notes tab (plan Task 5): the toolbar (search with its "/"
 * hint, the persisted sort, the status line, the dream chip, + New note) over
 * the three glass panes — category rail | list | detail — each scrolling on
 * its own, and on narrow screens the rail becomes a select with the note over
 * the list plus a Back button (vanilla notes.css @media 860px). The controller
 * (useNotesTab) owns routing, feeds, the stamp poll, the dirty gate and the
 * keyboard; this file only lays them out.
 */
import { useEffect, useState } from "react"

import { api as apiClient, type Api } from "@/api/client"
import { ConfirmDialog } from "@/components/ConfirmDialog"
import { t } from "@/lib/strings"
import { cn } from "cn"

import { CategoryRail, CategorySelect } from "./CategoryRail"
import { DreamDrawer } from "./DreamDrawer"
import { InboxView } from "./InboxView"
import { NoteEditor } from "./NoteEditor"
import { NoteList } from "./NoteList"
import { ActionButton, NoteView } from "./NoteView"
import { GlobalMeter } from "./notesUi"
import { chipText, noteNum } from "./notesModel"
import { useNotesTab } from "./useNotesTab"

export default function NotesPage({ api }: { api?: Api } = {}) {
  const client = api ?? apiClient
  const tab = useNotesTab(client)
  const s = tab.state
  const [globalOpen, setGlobalOpen] = useState(false)
  const now = Date.now() / 1000

  const cats = (s.ov?.stats?.categories ?? []).map((c) => c.slug).filter((x): x is string => !!x)
  const defaults = {
    category: ["all", "deleted", "inbox"].includes(s.cat) ? "" : s.cat,
    kind: s.cat === "mistakes" ? "mistake" : s.cat === "global" ? "pref" : "fact",
  }
  const openId = (id: string) => {
    const n = noteNum(id)
    const c = String(id).split("#")[0]
    tab.nav(c && String(id).includes("#") ? c : s.cat, n)
  }

  /* the editor takes focus when it opens (vanilla drawDetail → editor.focus) */
  useEffect(() => {
    if (s.editing) tab.editorRef.current?.focus()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [s.editing])

  const inboxView = s.cat === "inbox" && !s.q

  const strips = (
    <>
      {s.toast && (
        <div role="status" className="flex shrink-0 items-center gap-3 border-b border-border-line bg-surface-2 px-4 py-2 font-mono text-xs text-fg-2">
          <span className="min-w-0 truncate">{s.toast.label ?? s.toast.text}</span>
          {s.toast.batch && (
            <ActionButton variant="outline" onClick={tab.toastUndo}>
              {t("notes.undo")}
            </ActionButton>
          )}
        </div>
      )}
      {s.staleNote && (
        <div role="status" className="flex shrink-0 items-center gap-2 border-b border-border-line bg-surface-2 px-4 py-2 font-mono text-xs text-fg-2">
          <span>{t("notes.changedElsewhere")} —</span>
          <ActionButton variant="outline" onClick={tab.reloadStale}>
            {t("notes.reload")}
          </ActionButton>
        </div>
      )}
    </>
  )

  const detail = s.missing ? null : inboxView ? (
    tab.inboxItem ? (
      <InboxView item={tab.inboxItem} msg={s.detailMsg} onRestore={tab.inboxRestore} onDismiss={tab.inboxDismiss} onOpen={openId} />
    ) : (
      <p className="max-w-[46ch] text-sm text-fg-3">{t("notes.inboxPick")}</p>
    )
  ) : s.editing === "new" ? (
    <NoteEditor
      key="new"
      ref={tab.editorRef}
      note={null}
      cats={cats}
      defaults={defaults}
      msg={s.editorMsg}
      onSave={tab.save}
      onCancel={tab.cancelEdit}
      onDirty={tab.editorDirty}
    />
  ) : s.editing === "edit" && s.note ? (
    <NoteEditor
      key={s.note.id}
      ref={tab.editorRef}
      note={s.note}
      cats={cats}
      defaults={defaults}
      msg={s.editorMsg}
      onSave={tab.save}
      onCancel={tab.cancelEdit}
      onDirty={tab.editorDirty}
    />
  ) : s.note ? (
    <NoteView
      note={s.note}
      q={s.q}
      msg={s.detailMsg}
      onEdit={tab.startEdit}
      onDelete={tab.del}
      onRestore={tab.restore}
      onRevert={tab.revert}
      onOpen={openId}
      now={now}
    />
  ) : (
    <p className="max-w-[46ch] text-sm text-fg-3">{t("notes.pickNote")}</p>
  )

  const listPane = (
    <NoteList
      ov={s.ov}
      route={{ cat: s.cat, id: s.sel }}
      qBox={tab.qInput.trim()}
      list={s.list}
      listQ={s.listQ}
      inbox={s.inbox}
      inboxTotal={s.inboxTotal}
      missing={s.missing}
      sel={s.sel}
      offset={s.offset}
      glob={s.glob}
      now={now}
      onPickNote={tab.pickNote}
      onPickInbox={tab.pickInbox}
      onGotoPage={tab.gotoPage}
      globalOpen={globalOpen}
      onGlobalOpenChange={setGlobalOpen}
    />
  )

  const toolbar = (
    <div className="flex flex-wrap items-center gap-3">
      <div className="relative min-w-0 flex-[0_1_380px]">
        <input
          ref={tab.searchRef}
          type="search"
          value={tab.qInput}
          onChange={(e) => tab.setQInput(e.target.value)}
          placeholder={t("notes.search")}
          aria-label={t("notes.search")}
          aria-keyshortcuts="/"
          maxLength={300}
          autoComplete="off"
          className="h-8 w-full rounded-lg border border-input bg-transparent pr-8 pl-2.5 text-sm text-fg placeholder:text-fg-3"
        />
        <kbd aria-hidden="true" className="pointer-events-none absolute top-1/2 right-2 -translate-y-1/2 rounded-[3px] border border-border-line px-1 font-mono text-[11px] text-fg-3">
          /
        </kbd>
      </div>
      <label className="flex items-center gap-2 text-xs font-medium text-fg-3">
        {t("notes.sort")}
        <select
          value={s.sort}
          disabled={!!tab.qInput.trim()}
          onChange={(e) => tab.onSortChange(e.target.value)}
          className="h-8 rounded-lg border border-input bg-transparent px-2 text-sm text-fg disabled:opacity-50"
        >
          <option value="updated">{t("notes.sort.updated")}</option>
          <option value="hits">{t("notes.sort.hits")}</option>
          <option value="created">{t("notes.sort.created")}</option>
        </select>
      </label>
      {s.status && (
        <span role="status" className="font-mono text-xs text-err">
          {s.status}
        </span>
      )}
      <span className="ml-auto" />
      {s.ov?.dream && (
        <button
          type="button"
          onClick={tab.openDrawer}
          aria-haspopup="dialog"
          className={cn(
            "inline-flex h-8 min-w-0 items-center gap-2 rounded-lg border px-3 font-mono text-xs",
            s.dreamActive ? "border-accent/40 text-accent" : "border-border-line bg-surface text-fg-2 hover:border-fg-3 hover:text-fg",
          )}
        >
          <i className={cn("size-[7px] shrink-0 rounded-[1px]", s.dreamActive ? "live-pulse bg-accent" : "bg-fg-3")} />
          <span className="truncate">{chipText(s.ov.dream, s.runs[0], Date.now())}</span>
        </button>
      )}
      <button
        type="button"
        onClick={tab.newNote}
        aria-keyshortcuts="n"
        className="inline-flex h-8 shrink-0 items-center justify-center rounded-lg bg-primary px-2.5 text-sm font-medium whitespace-nowrap text-primary-foreground hover:bg-primary/80"
      >
        {t("notes.newNote")}
      </button>
    </div>
  )

  if (!s.routed && !s.missing) {
    return (
      <div className="flex h-full min-h-0 flex-col gap-3">
        {toolbar}
        <section className="glass-panel corner-bracket flex min-h-0 flex-1 items-center justify-center">
          <p role="status" className="font-mono text-xs text-fg-3">
            {s.status ?? t("ui.connecting")}
          </p>
        </section>
      </div>
    )
  }

  const globalMeter =
    s.cat === "global" && s.ov?.global && typeof s.ov.global.tokens === "number" && typeof s.ov.global.cap === "number" ? (
      <div className="flex items-center gap-2">
        <GlobalMeter tokens={s.ov.global.tokens} cap={s.ov.global.cap} target={s.ov.global.target ?? 0} className="flex-1" />
        <span className="tnum font-mono text-[10px] text-fg-3">
          {t("notes.globalTokens", { tokens: s.ov.global.tokens, cap: s.ov.global.cap })}
        </span>
      </div>
    ) : null

  return (
    <div className="flex h-full min-h-0 flex-col gap-3">
      {toolbar}
      {tab.narrow ? (
        <div className="flex min-h-0 flex-1 flex-col gap-3">
          <div className="flex shrink-0 flex-col gap-2">
            <CategorySelect ov={s.ov} cat={s.cat} onPick={(c) => tab.nav(c, null)} />
            {globalMeter}
          </div>
          {s.sel != null || s.editing ? (
            <section aria-label="Note detail" className="glass-panel corner-bracket flex min-h-0 flex-1 flex-col overflow-hidden">
              <div className="shrink-0 p-2">
                <ActionButton variant="ghost" onClick={() => tab.nav(s.cat, null)}>
                  {t("notes.back")}
                </ActionButton>
              </div>
              {strips}
              <div className="min-h-0 flex-1 overflow-y-auto overscroll-contain p-3">{detail}</div>
            </section>
          ) : (
            <section aria-label="Notes" className="glass-panel corner-bracket flex min-h-0 flex-1 flex-col overflow-hidden">
              {listPane}
            </section>
          )}
        </div>
      ) : (
        <div className="grid min-h-0 flex-1 gap-3 [grid-template-columns:220px_minmax(300px,400px)_minmax(0,1fr)]">
          <section aria-label="Categories" className="glass-panel corner-bracket min-h-0 overflow-hidden">
            {s.ov && <CategoryRail ov={s.ov} cat={s.cat} onPick={(c) => tab.nav(c, null)} />}
          </section>
          <section aria-label="Notes" className="glass-panel corner-bracket flex min-h-0 flex-col overflow-hidden">
            {listPane}
          </section>
          <section aria-label="Note detail" className="glass-panel corner-bracket flex min-h-0 flex-col overflow-hidden">
            {strips}
            <div className="min-h-0 flex-1 overflow-y-auto overscroll-contain p-4">{detail}</div>
          </section>
        </div>
      )}
      <DreamDrawer
        open={s.drawerOpen}
        onOpenChange={(open) => {
          if (!open) tab.closeDrawer()
        }}
        dream={s.ov?.dream ?? null}
        runs={s.runs}
        msg={s.drawerMsg}
        onRun={tab.dreamRun}
        onCancel={tab.dreamCancel}
        onUndoRun={tab.undoRun}
        loadBatch={tab.loadBatch}
        now={Date.now()}
      />
      <ConfirmDialog
        open={tab.confirmAction != null}
        onOpenChange={(open) => {
          if (!open) tab.confirmKeep()
        }}
        title={t("notes.discard")}
        onConfirm={() => tab.confirmAction?.()}
      />
    </div>
  )
}