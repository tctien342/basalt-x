/**
 * NoteList — the notes list pane (vanilla renderListHead / renderGlobalPreview /
 * renderList / noteRow / inboxRow / renderPager): the head names the category or
 * the live search, the Global block gets its collapsible preview, rows carry the
 * stale/similar/deleted badges + hits + relative time, search results are grouped
 * by category with <mark> highlights, and the inbox view lists its own rows.
 * Every data field renders as text (the textContent rule).
 */
import type { InboxItem, NotesListResponse, NotesOverview } from "@/api/types"
import { t } from "@/lib/strings"

import { GlobalMeter, Highlight, NoteBadge } from "./notesUi"
import {
  PAGE,
  TOKEN_CAP,
  catLabel,
  emptyText,
  groupResults,
  isStale,
  railOrder,
  relTime,
  inboxBadge,
  inboxStatusText,
  snippet,
  splitResults,
  when,
  type NotesRoute,
} from "./notesModel"

export interface NoteListProps {
  ov: NotesOverview | null
  route: NotesRoute
  /** The live search-box value — the head and the empty states name exactly what the box holds. */
  qBox: string
  list: NotesListResponse | null
  listQ: string
  inbox: InboxItem[]
  inboxTotal: number
  missing: boolean
  sel: number | null
  offset: number
  glob: { rev?: number; text?: string; tokens?: number; cap?: number; target?: number } | null
  now: number
  onPickNote(note: { note?: number | null; category?: string }): void
  onPickInbox(item: InboxItem): void
  onGotoPage(offset: number): void
  /** The global preview's <details> open state survives refreshes (vanilla keeps it). */
  globalOpen: boolean
  onGlobalOpenChange(open: boolean): void
}

function countLabel(n: number): string {
  return n === 1 ? t("notes.countOne", { n }) : t("notes.countMany", { n })
}

export function NoteList(props: NoteListProps) {
  const { ov, route, qBox, list, listQ, inbox, inboxTotal, missing, sel, glob, now } = props
  const cat = route.cat
  const inboxView = cat === "inbox" && !qBox
  const aboutRow = (ov?.stats?.categories ?? []).find((c) => c.slug === cat)
  const count = inboxView
    ? inboxTotal || inbox.length
    : list
      ? listQ
        ? (list.notes ?? []).length
        : (list.total ?? 0)
      : 0

  /* ---- head ---- */
  const head = (
    <div className="shrink-0 px-4 pt-3 pb-2">
      <div className="flex items-baseline gap-2">
        <b className="text-[15px] leading-snug font-semibold text-fg">
          {qBox ? t("notes.searchResults") : catLabel(cat)}
        </b>
        <span className="tnum font-mono text-[11px] text-fg-3">
          {qBox ? count : countLabel(count)}
        </span>
      </div>
      {qBox ? (
        <p className="mt-0.5 text-xs break-words text-fg-3">{t("notes.searchScope", { q: qBox })}</p>
      ) : inboxView ? (
        <p className="mt-0.5 text-xs text-fg-3">{t("notes.inboxAbout")}</p>
      ) : aboutRow?.about ? (
        <p className="mt-0.5 text-xs break-words text-fg-3">{aboutRow.about}</p>
      ) : null}
    </div>
  )

  /* ---- global block preview (only on the global category, never while searching) ---- */
  const globalPreview =
    cat === "global" && !qBox && glob ? (
      <div className="shrink-0 px-4 pb-3">
        <details
          open={props.globalOpen}
          onToggle={(e) => props.onGlobalOpenChange((e.target as HTMLDetailsElement).open)}
          className="group"
        >
          <summary className="cursor-pointer font-mono text-xs text-fg-2 select-none">
            {t("notes.blockPreview", { rev: glob.rev ?? "-", tokens: glob.tokens ?? "-", cap: glob.cap ?? TOKEN_CAP })}
          </summary>
          <div className="mt-2 flex flex-col gap-2">
            {typeof glob.tokens === "number" && typeof glob.cap === "number" && (
              <GlobalMeter tokens={glob.tokens} cap={glob.cap} target={glob.target ?? 0} />
            )}
            <pre className="max-h-[260px] overflow-auto rounded-[6px] border border-border-line bg-surface-2 p-3 font-mono text-xs leading-relaxed whitespace-pre-wrap break-words text-fg-2">
              {glob.text || t("notes.blockEmpty")}
            </pre>
            <p className="text-xs text-fg-3">{t("notes.blockNote")}</p>
          </div>
        </details>
      </div>
    ) : null

  /* ---- rows ---- */
  let rows: React.ReactNode
  if (missing) {
    rows = <p className="max-w-[46ch] p-4 text-fg-3">{t("notes.noStore")}</p>
  } else if (inboxView) {
    rows = inbox.length ? (
      <div className="flex flex-col">
        {inbox.map((n) => (
          <InboxRow key={n.id} item={n} sel={sel} now={now} onPick={props.onPickInbox} />
        ))}
      </div>
    ) : (
      <p className="max-w-[46ch] p-4 text-fg-3">{t("notes.inboxEmpty")}</p>
    )
  } else if (!list) {
    rows = null
  } else if (!(list.notes ?? []).length) {
    rows = <p className="max-w-[46ch] p-4 text-fg-3">{emptyText(cat, qBox)}</p>
  } else if (listQ) {
    rows = (
      <GroupedRows
        split={splitResults(list.notes, listQ)}
        order={railOrder(ov)}
        q={listQ}
        sel={sel}
        now={now}
        onPick={props.onPickNote}
      />
    )
  } else {
    const showCat = cat === "all" || cat === "deleted"
    rows = (
      <div className="flex flex-col">
        {(list.notes ?? []).map((n) => (
          <NoteRow key={n.id} note={n} q="" sel={sel} now={now} showCat={showCat} onPick={props.onPickNote} />
        ))}
      </div>
    )
  }

  /* ---- pager ---- */
  const total = inboxView ? inboxTotal : listQ ? 0 : (list?.total ?? 0)
  const offset = props.offset
  const pager =
    total > PAGE ? (
      <div className="flex shrink-0 items-center justify-between gap-2 border-t border-border-line px-3 py-2 text-xs text-fg-3">
        <PagerButton disabled={offset <= 0} onClick={() => props.onGotoPage(Math.max(0, offset - PAGE))}>
          {t("notes.prev")}
        </PagerButton>
        <span className="tnum font-mono">
          {t("notes.rangeOf", { a: offset + 1, b: Math.min(total, offset + PAGE), n: total })}
        </span>
        <PagerButton disabled={offset + PAGE >= total} onClick={() => props.onGotoPage(offset + PAGE)}>
          {t("notes.next")}
        </PagerButton>
      </div>
    ) : null

  return (
    <>
      {head}
      {globalPreview}
      <div className="min-h-0 flex-1 overflow-y-auto overscroll-contain border-t border-border-line">
        {rows}
      </div>
      {pager}
    </>
  )
}

function PagerButton({ disabled, onClick, children }: { disabled: boolean; onClick(): void; children: React.ReactNode }) {
  return (
    <button
      type="button"
      disabled={disabled}
      onClick={onClick}
      className="h-6 rounded-[4px] border border-border-line px-2 text-xs text-fg-2 hover:bg-surface-2 hover:text-fg disabled:pointer-events-none disabled:opacity-40"
    >
      {children}
    </button>
  )
}

interface RowBase {
  sel: number | null
  now: number
}

/** One note row: title + one-line preview (search-snippet when searching), meta, badges. */
function NoteRow({
  note,
  q,
  showCat,
  sel,
  now,
  onPick,
}: RowBase & { note: import("@/api/types").NoteSummary; q: string; showCat: boolean; onPick(note: { note?: number | null; category?: string }): void }) {
  const current = note.note != null && note.note === sel
  const preview = q ? snippet(note.text, q) : String(note.text ?? "").replace(/\s+/g, " ")
  const stale = isStale(note, now)
  return (
    <button
      type="button"
      aria-current={current}
      onClick={() => onPick(note)}
      className={cn2(
        "block w-full min-w-0 border-b border-border-line border-s-2 border-s-transparent px-3 py-2 text-left",
        "hover:bg-surface-2",
        current && "border-s-accent bg-surface-3",
      )}
    >
      <span className={cn2("block truncate text-[13px] leading-snug font-semibold", note.deleted ? "text-fg-3 line-through" : "text-fg")}>
        <Highlight text={note.title} query={q} />
      </span>
      <span className="block truncate text-[13px] leading-snug text-fg-2">
        <Highlight text={preview} query={q} />
      </span>
      <span className="mt-0.5 flex min-w-0 items-center gap-2 font-mono text-[11px] whitespace-nowrap text-fg-3">
        {showCat && <span className="text-fg-2">{catLabel(note.category)}</span>}
        <span title={t("notes.updatedTitle", { when: when(note.updated) })}>{relTime(note.updated, now)}</span>
        <span>{t("notes.hits", { n: note.hits ?? 0 })}</span>
        <span className="ml-auto flex gap-1">
          {note.deleted != null && <NoteBadge tone="err">{t("notes.badge.deleted")}</NoteBadge>}
          {stale && <NoteBadge tone="warn">{t("notes.badge.stale")}</NoteBadge>}
          {note.near && <NoteBadge>{t("notes.badge.similar")}</NoteBadge>}
        </span>
      </span>
    </button>
  )
}

/** Search results: literal matches grouped by category, then the vector neighbours. */
function GroupedRows({
  split,
  order,
  q,
  sel,
  now,
  onPick,
}: RowBase & {
  split: { literal: import("@/api/types").NoteSummary[]; related: import("@/api/types").NoteSummary[] }
  order: string[]
  q: string
  onPick(note: { note?: number | null; category?: string }): void
}) {
  const groups = groupResults(split.literal, order)
  const related = split.related
  return (
    <div className="flex flex-col">
      {groups.map((g) => (
        <div key={g.cat} className="contents">
          <GroupHeader label={catLabel(g.cat)} count={g.rows.length} />
          {g.rows.map((n) => (
            <NoteRow key={n.id} note={n} q={q} sel={sel} now={now} showCat={false} onPick={onPick} />
          ))}
        </div>
      ))}
      {related.length > 0 && (
        <div className="contents">
          <GroupHeader label={t("notes.related")} count={related.length} quiet />
          {related.map((n) => (
            <NoteRow key={n.id} note={n} q={q} sel={sel} now={now} showCat onPick={onPick} />
          ))}
        </div>
      )}
    </div>
  )
}

function GroupHeader({ label, count, quiet }: { label: string; count: number; quiet?: boolean }) {
  return (
    <div
      className={
        quiet
          ? "flex items-baseline gap-2 border-t border-border-line px-4 py-1.5 text-[11px] font-medium text-fg-3"
          : "flex items-baseline gap-2 border-b border-border-line bg-surface-2 px-4 py-1.5 text-[11px] font-semibold text-fg-2"
      }
    >
      <span>{label}</span>
      <span className="tnum font-mono font-normal text-fg-3">{count}</span>
    </div>
  )
}

/** One inbox row: title (or the text's first line), preview, status badge. */
function InboxRow({ item, sel, now, onPick }: RowBase & { item: InboxItem; onPick(item: InboxItem): void }) {
  const current = item.id != null && item.id.split("#").pop() === String(sel)
  const title = item.title || String(item.text ?? "").split("\n")[0]
  return (
    <button
      type="button"
      aria-current={current}
      onClick={() => onPick(item)}
      className={cn2(
        "block w-full min-w-0 border-b border-border-line border-s-2 border-s-transparent px-3 py-2 text-left",
        "hover:bg-surface-2",
        current && "border-s-accent bg-surface-3",
      )}
    >
      <span className="block truncate text-[13px] leading-snug font-semibold text-fg">{title}</span>
      <span className="block truncate text-[13px] leading-snug text-fg-2">
        {String(item.text ?? "").replace(/\s+/g, " ")}
      </span>
      <span className="mt-0.5 flex min-w-0 items-center gap-2 font-mono text-[11px] whitespace-nowrap text-fg-3">
        <span className="text-fg-2">{catLabel(item.category)}</span>
        <span title={t("notes.createdTitle", { when: when(item.created) })}>{relTime(item.created, now)}</span>
        <span className="ml-auto">
          <NoteBadge tone={inboxBadge(item.status)}>{inboxStatusText(item.status)}</NoteBadge>
        </span>
      </span>
    </button>
  )
}

function cn2(...parts: (string | false | undefined | null)[]): string {
  return parts.filter(Boolean).join(" ")
}