/**
 * Overview feature frames (plan Task 3): the glass section frame with the
 * "NN /" index header and corner bracket (DESIGN.md §4/§7), the segmented
 * meter (§7: exact used/limit caption, ~600ms fill) and the vanilla SVG
 * sparkline (serve/web/basalt-x.js lines()/poly()/spark()).
 */
import { useRef, type ReactNode } from "react"

import { cn } from "cn"

/* ---------- Panel: the one glass frame for every section ---------- */

export interface PanelProps {
  /** Section index shown as "NN /" in the header (DESIGN.md §4). */
  index?: string
  title: string
  /** Muted mono metadata beside the title (scope, cadence, model name). */
  sub?: ReactNode
  /** Extra header-right content (chips, toggles). */
  aside?: ReactNode
  className?: string
  bodyClassName?: string
  children: ReactNode
  /** Edge-glow traffic pulse (§8) — one short pulse, not a loop. */
  traffic?: boolean
}

export function Panel({ index, title, sub, aside, className, bodyClassName, children, traffic }: PanelProps) {
  return (
    <section className={cn("glass-panel corner-bracket min-w-0 p-3.5", traffic && "panel-traffic", className)}>
      <header className="mb-3 flex min-w-0 flex-wrap items-baseline gap-2.5">
        {index && (
          <span className="font-mono text-[9px] font-medium uppercase tracking-[0.1em] text-fg-3">{index} /</span>
        )}
        <h2 className="text-[14px] font-medium text-fg">{title}</h2>
        {sub != null && <span className="min-w-0 truncate font-mono text-[10px] text-fg-3">{sub}</span>}
        {aside && <span className="ml-auto flex min-w-0 items-center gap-2">{aside}</span>}
      </header>
      <div className={cn("min-w-0", bodyClassName)}>{children}</div>
    </section>
  )
}

/* ---------- Tag: the thin rectangular metadata badge (§7) ---------- */

export function Tag({
  children,
  tone = "line",
  title,
  className,
}: {
  children: ReactNode
  tone?: "line" | "accent" | "ok" | "info" | "warn" | "err" | "muted"
  title?: string
  className?: string
}) {
  const tones: Record<string, string> = {
    line: "border-border-line bg-surface-2 text-fg-2",
    accent: "border-accent/45 bg-accent/10 text-accent",
    ok: "border-ok/45 bg-ok/10 text-ok",
    info: "border-info/45 bg-info/10 text-info",
    warn: "border-warn/45 bg-warn/10 text-warn",
    err: "border-err/45 bg-err/10 text-err",
    muted: "border-border-line bg-surface-2 text-fg-3",
  }
  return (
    <span
      title={title}
      className={cn(
        "inline-flex w-fit shrink-0 items-center gap-1 rounded-[3px] border px-1 py-px font-mono text-[10px] leading-[1.4] whitespace-nowrap",
        tones[tone],
        className,
      )}
    >
      {children}
    </span>
  )
}

/* ---------- Meter: segmented fill with an exact caption (§7) ---------- */

export function Meter({
  fraction,
  level = "",
  mark,
  label,
  className,
}: {
  /** 0..1; clamped by the vanilla bar(). */
  fraction: number | null | undefined
  level?: "" | "warn" | "err"
  /** Optional target mark position 0..1 (the notes global-block meter). */
  mark?: number | null
  label?: string
  className?: string
}) {
  const f = Math.min(1, Math.max(0, fraction ?? 0))
  const fill =
    level === "err" ? "var(--err)" : level === "warn" ? "var(--warn)" : "linear-gradient(90deg, var(--accent-2), var(--accent))"
  return (
    <span
      role="img"
      aria-label={label}
      className={cn("relative block h-1 overflow-visible rounded-[2px] bg-surface-3", className)}
    >
      <span
        className="block h-full rounded-[2px] transition-[width] duration-[600ms] ease-out"
        style={{
          width: `${(f * 100).toFixed(1)}%`,
          background: fill,
          maskImage: "repeating-linear-gradient(90deg, #000 0 7px, transparent 7px 9px)",
          WebkitMaskImage: "repeating-linear-gradient(90deg, #000 0 7px, transparent 7px 9px)",
        }}
      />
      {mark != null && (
        <b
          className="absolute -top-0.5 -bottom-0.5 w-0.5 rounded-[1px] bg-fg-2"
          style={{ left: `${(Math.min(1, Math.max(0, mark)) * 100).toFixed(1)}%`, marginLeft: "-1px" }}
        />
      )}
    </span>
  )
}

/* ---------- InfoBox: the vanilla box() — a titled dl of label/value rows ---------- */

/** Vanilla `box`: rows whose value is null are skipped; an all-empty box renders nothing. */
export function InfoBox({ title, items }: { title: string; items: [string, string | null | undefined][] }) {
  const rows = items.filter(([, value]) => value != null && value !== "")
  if (!rows.length) return null
  return (
    <section className="min-w-0 rounded-md border border-border-line bg-surface px-3 py-2.5">
      <h3 className="mb-1.5 text-[11px] font-semibold text-fg">{title}</h3>
      <dl className="font-mono text-[10px] leading-[1.35]">
        {rows.map(([label, value]) => (
          <div key={label} className="flex items-baseline justify-between gap-2.5 border-t border-border-line/60 py-1.25 first:border-t-0">
            <dt className="min-w-0 text-fg-3">{label}</dt>
            <dd className="text-right text-fg tnum">{value}</dd>
          </div>
        ))}
      </dl>
    </section>
  )
}

/* ---------- Sparkline: the vanilla SVG trend (lines()/poly()/spark()) ---------- */

const num = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v)

/** Vanilla `lines`: polyline point segments in a 0..W × 0..100 box; a null sample breaks the line. */
export function lineSegments(a: (number | null)[], y: (v: number) => number, W = 100): string[][] {
  const out: string[][] = []
  let cur: string[] = []
  a.forEach((v, i) => {
    if (v == null) {
      if (cur.length) out.push(cur)
      cur = []
      return
    }
    cur.push(`${((i / (a.length - 1)) * W).toFixed(2)},${y(v).toFixed(2)}`)
  })
  if (cur.length) out.push(cur)
  return out.map((c) => (c.length === 1 ? [c[0], c[0].replace(/^[\d.]+/, (x) => String(+x + 0.01))] : c))
}

/**
 * Vanilla `spark`/`sbChart` as React: a filled trend line in a 0..100 box.
 * `max` scales like spark(); `lo`/`hi` scale like sbChart(); `limit` draws the
 * dashed top line. aria-hidden decoration — every value has a text reading.
 */
export function Sparkline({
  values,
  lo,
  hi,
  max,
  limit,
  stroke = "var(--accent)",
  fill = "var(--accent)",
  className,
}: {
  values: (number | null)[]
  lo?: number
  hi?: number
  max?: number
  limit?: number | null
  stroke?: string
  fill?: string
  className?: string
}) {
  const gid = useRef(`sp${Math.random().toString(36).slice(2, 8)}`).current
  const y =
    lo != null && hi != null
      ? (v: number) => Math.min(99, Math.max(1, 100 - ((v - lo) / (hi - lo || 1)) * 100))
      : (v: number) => 100 - (max ? (Math.min(v, max) / max) * 96 : 0) - 2
  const segs = lineSegments(values, y)
  const area = (pts: string[]) => `${pts[0].split(",")[0]},100 ${pts.join(" ")} ${pts[pts.length - 1].split(",")[0]},100`
  return (
    <svg
      viewBox="0 0 100 100"
      preserveAspectRatio="none"
      aria-hidden="true"
      className={cn("block h-full w-full", className)}
    >
      <defs>
        <linearGradient id={gid} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" style={{ stopColor: fill, stopOpacity: 0.16 }} />
          <stop offset="1" style={{ stopColor: fill, stopOpacity: 0.02 }} />
        </linearGradient>
      </defs>
      <line x1="0" y1="100" x2="100" y2="100" stroke="var(--border-line)" strokeWidth="1" vectorEffect="non-scaling-stroke" />
      {limit != null && limit > 0 && (
        <line x1="0" y1="1" x2="100" y2="1" stroke="var(--fg-3)" strokeWidth="1" strokeDasharray="2 3" vectorEffect="non-scaling-stroke" />
      )}
      {segs.map((p, i) => (
        <g key={i}>
          <polygon points={area(p)} fill={`url(#${gid})`} />
          <polyline
            points={p.join(" ")}
            fill="none"
            stroke={stroke}
            strokeWidth="1.5"
            vectorEffect="non-scaling-stroke"
            strokeLinejoin="round"
          />
        </g>
      ))}
    </svg>
  )
}
