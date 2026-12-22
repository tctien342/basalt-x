/**
 * Notes summary card — the vanilla drawNotes port: the store's own figures
 * (Live / Deleted / Store), the global-block meter with its dream-target mark
 * and level (err over cap, warn over target), the category badges and the
 * dream line. Problem states keep the vanilla words (locked / off /
 * unavailable).
 */
import type { NotesOverview } from "@/api/types"

import { Meter } from "./Frame"
import { fmt } from "./format"
import { t } from "@/lib/strings"

const num = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v)

export type NotesProblem = string | null

/** Vanilla pollNotes error mapping: locked / 404 off / store unavailable. */
export function notesProblem(error: unknown): NotesProblem {
  if (!error) return null
  const status = (error as { status?: number }).status
  const message = String((error as { message?: string }).message ?? "")
  if (status === 401) return t("ov.kpi.notesLocked")
  if (/404/.test(message)) return t("ov.kpi.notesOff")
  return t("ov.kpi.notesUnavailable")
}

interface CategoryStat {
  slug?: string
  live?: number
}

export function NotesCard({ overview, problem }: { overview: NotesOverview | undefined; problem: NotesProblem }) {
  if (!overview)
    return <p className="px-1 py-2 font-mono text-[11px] text-fg-3">{problem ?? t("ov.kpi.notesUnavailable")}</p>
  const st = (overview.stats ?? {}) as { live?: unknown; deleted?: unknown; bytes?: unknown; categories?: CategoryStat[] }
  const g = overview.global ?? {}
  const d = (overview.dream ?? {}) as { active?: boolean; step?: string; last_night?: string; window?: string }

  const cap = num(g.cap) && g.cap > 0 ? g.cap : 0
  const tokens = num(g.tokens) ? g.tokens : 0
  const level = cap && tokens > cap ? "err" : cap && num(g.target) && tokens > g.target ? "warn" : ""

  return (
    <div className="flex min-w-0 flex-col gap-3">
      <div className="grid grid-cols-3 gap-2">
        {(
          [
            [t("ov.notes.live"), num(st.live) ? fmt(st.live) : "-"],
            [t("ov.notes.deleted"), num(st.deleted) ? fmt(st.deleted) : "-"],
            [t("ov.notes.store"), num(st.bytes) ? `${(st.bytes / 1024).toFixed(0)} KiB` : "-"],
          ] as const
        ).map(([k, v]) => (
          <div key={k} className="flex min-w-0 flex-col gap-0.5">
            <span className="font-mono text-[9px] uppercase tracking-[0.1em] text-fg-3">{k}</span>
            <b className="truncate text-[15px] font-medium text-fg tnum">{v}</b>
          </div>
        ))}
      </div>
      <div className="min-w-0">
        <div className="mb-1.5 flex items-baseline justify-between gap-2">
          <span className="text-[11px] font-medium text-fg-2">{t("ov.notes.globalBlock")}</span>
          <span className="font-mono text-[10px] text-fg-2 tnum">
            {num(g.tokens) ? t("ov.notes.globalValue", { tokens: fmt(g.tokens), cap: fmt(g.cap) }) : "-"}
          </span>
        </div>
        <Meter
          fraction={cap ? tokens / cap : 0}
          level={level}
          mark={cap && num(g.target) ? g.target / cap : null}
          label={`${tokens} of ${g.cap ?? "?"} tokens${num(g.target) ? `; ${t("ov.notes.targetMark", { n: fmt(g.target) })}` : ""}`}
        />
        {num(g.rev) && <p className="mt-1 font-mono text-[9.5px] text-fg-3">{t("ov.notes.globalRev", { rev: g.rev })}</p>}
      </div>
      {Array.isArray(st.categories) && st.categories.length > 0 && (
        <div className="flex flex-wrap gap-1">
          {st.categories.map((c) => (
            <span key={c.slug} className="inline-flex items-center gap-1 rounded-[4px] border border-border-line bg-surface-2 px-1.5 py-0.5 font-mono text-[10px] text-fg-2">
              {c.slug} <i className="not-italic text-fg-3">{c.live}</i>
            </span>
          ))}
        </div>
      )}
      <p className={d.active ? "font-mono text-[10.5px] text-info" : "font-mono text-[10.5px] text-fg-3"}>
        {d.active
          ? d.step
            ? t("ov.notes.dreamStep", { step: d.step })
            : t("ov.notes.dreamRunning")
          : d.last_night
            ? t("ov.notes.dreamNight", { night: d.last_night, window: d.window ?? t("ov.notes.window") })
            : t("ov.notes.dreamNone", { window: d.window ?? t("ov.notes.window") })}
      </p>
    </div>
  )
}
