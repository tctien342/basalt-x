/**
 * The notes tab's small presentational parts: the thin rectangular badge
 * (word + tone, never colour alone — DESIGN.md §5/§7), the global-block meter
 * (§7: thin segmented fill + exact used/limit caption + the dream-target mark)
 * and the <mark> highlighter (the vanilla highlight() rule: text nodes and
 * marks only — data never becomes markup).
 */
import { type ReactNode } from "react"
import { cn } from "cn"

import { t } from "@/lib/strings"

import { highlightSegments } from "./notesModel"

const TONES = {
  line: "border-border-line text-fg-2",
  ok: "border-border-line text-ok",
  warn: "border-warn/40 bg-warn/10 text-warn",
  err: "border-err/40 bg-err/10 text-err",
  accent: "border-accent/40 bg-accent/10 text-accent",
} as const

export type NoteTone = keyof typeof TONES

export function NoteBadge({ tone = "line", className, children }: { tone?: NoteTone; className?: string; children: ReactNode }) {
  return (
    <span
      className={cn(
        "inline-flex items-center rounded-[3px] border px-1.5 py-px font-mono text-[10px] leading-[1.5] font-medium whitespace-nowrap",
        TONES[tone],
        className,
      )}
    >
      {children}
    </span>
  )
}

/** The global-block meter: fill + dream-target mark + the exact caption (vanilla gmeter). */
export function GlobalMeter({
  tokens,
  cap,
  target,
  className,
}: {
  tokens: number
  cap: number
  target: number
  className?: string
}) {
  const fill = cap > 0 ? Math.min(100, (tokens / cap) * 100) : 0
  const mark = cap > 0 ? Math.min(100, (target / cap) * 100) : 0
  const over = tokens > cap
  return (
    <span
      role="img"
      aria-label={t("notes.gaugeTitle", { tokens, cap, target })}
      title={t("notes.gaugeTitle", { tokens, cap, target })}
      data-level={over ? "warn" : undefined}
      className={cn("relative block h-1.5 overflow-hidden rounded-full bg-accent/15", className)}
    >
      <i
        className={cn("absolute inset-y-0 left-0 rounded-full transition-[width] duration-[600ms]", over ? "bg-warn" : "bg-accent")}
        style={{ width: `${fill}%` }}
      />
      <b
        className="absolute inset-y-0 w-0.5 bg-fg"
        style={{ left: `${mark}%` }}
        title={t("notes.dreamTarget", { target })}
      />
    </span>
  )
}

/** Text with query-word <mark>s — the vanilla highlight(): segments are text only. */
export function Highlight({ text, query, className }: { text?: string | null; query: string; className?: string }) {
  const segs = highlightSegments(text, query)
  return (
    <span className={className}>
      {segs.map((s, i) =>
        s.mark ? (
          <mark key={i} className="rounded-[2px] bg-accent/25 px-px text-inherit">
            {s.text}
          </mark>
        ) : (
          s.text
        ),
      )}
    </span>
  )
}