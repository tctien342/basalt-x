/**
 * CategoryRail — the notes tab's category rail (vanilla renderRail) and its
 * narrow-screen <select> form (renderCatSelect): per-category counts with the
 * category's `about` as the hint, the global block's meter inside its item,
 * the inbox/all/deleted entries after a separator, and the store footer.
 * Selection is `aria-current` (mint edge + raised fill), never colour alone.
 */
import { cn } from "cn"

import type { NotesOverview } from "@/api/types"
import { t } from "@/lib/strings"

import { GlobalMeter } from "./notesUi"
import { catLabel, inboxCount, railOrder, size } from "./notesModel"

interface RailProps {
  ov: NotesOverview | null
  cat: string
  onPick(slug: string): void
}

function railData(ov: NotesOverview | null) {
  const st = ov?.stats
  const by = new Map((st?.categories ?? []).map((c) => [c.slug ?? "", c]))
  return { st, by, g: ov?.global }
}

export function CategoryRail({ ov, cat, onPick }: RailProps) {
  const { st, by, g } = railData(ov)
  const item = (slug: string, count: number | undefined, label: string) => {
    const c = by.get(slug)
    const current = cat === slug
    return (
      <button
        key={slug}
        type="button"
        aria-current={current}
        title={c?.about || undefined}
        onClick={() => onPick(slug)}
        className={cn(
          "flex w-full flex-wrap items-baseline justify-between gap-x-2 rounded-[6px] border-s-2 border-s-transparent px-2.5 py-1.5 text-left text-[13px] leading-snug font-medium text-fg-2",
          "hover:bg-surface-2 hover:text-fg",
          current && "border-s-accent bg-surface-3 text-fg",
        )}
      >
        <span className="min-w-0 truncate">{label}</span>
        <span className="tnum shrink-0 font-mono text-[11px] text-fg-3">{count ?? 0}</span>
        {slug === "global" && typeof g?.tokens === "number" && typeof g?.cap === "number" && (
          <span className="mt-1 flex w-full flex-col gap-1">
            <GlobalMeter tokens={g.tokens} cap={g.cap} target={g.target ?? 0} />
            <span className="font-mono text-[10px] text-fg-3">
              {t("notes.globalTokens", { tokens: g.tokens, cap: g.cap })}
            </span>
          </span>
        )}
      </button>
    )
  }
  return (
    <nav aria-label="Categories" className="flex min-h-0 flex-col gap-0.5 overflow-y-auto overscroll-contain p-2">
      {railOrder(ov).map((slug) => item(slug, by.get(slug)?.live, catLabel(slug)))}
      <hr className="my-1.5 border-border-line" />
      {item("inbox", inboxCount(ov), t("notes.inbox"))}
      {item("all", st?.live, t("notes.allNotes"))}
      {item("deleted", st?.deleted, t("notes.deleted"))}
      <p className="mt-auto truncate px-1.5 pt-3 font-mono text-[10px] text-fg-3">
        {t("notes.railFoot", { live: st?.live ?? "-", deleted: st?.deleted ?? "-", size: size(st?.bytes) })}
      </p>
    </nav>
  )
}

/** The narrow-screen category select: "Mistakes (2)" options (vanilla renderCatSelect). */
export function CategorySelect({ ov, cat, onPick }: RailProps) {
  const { st, by } = railData(ov)
  const option = (slug: string, count: number | undefined) => (
    <option key={slug} value={slug}>
      {`${catLabel(slug)} (${count ?? 0})`}
    </option>
  )
  return (
    <select
      aria-label="Category"
      value={cat}
      onChange={(e) => onPick(e.target.value)}
      className="h-9 w-full rounded-lg border border-input bg-transparent px-2 text-sm text-fg"
    >
      {railOrder(ov).map((slug) => option(slug, by.get(slug)?.live))}
      {option("inbox", inboxCount(ov))}
      {option("all", st?.live)}
      {option("deleted", st?.deleted)}
    </select>
  )
}