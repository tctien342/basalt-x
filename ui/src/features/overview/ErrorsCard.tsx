/**
 * Recent errors card — the vanilla noteErrors/drawErrors port: engine/server
 * error log lines merged with failed requests, newest first, capped at the
 * vanilla ERRMAX (6), each row = time + word badge (never colour alone) +
 * text. The conversation-cache log lines keep their raw text (shortLog is the
 * monitor's job).
 */
import type { MetricsRequest } from "@/api/types"

import { Tag } from "./Frame"
import { clock } from "./format"
import { t } from "@/lib/strings"

export interface ErrLine {
  /** Epoch seconds, as the log/report it. */
  t: number
  what: "server" | "engine" | "request"
  msg: string
  key?: number | string
}

export const ERRMAX = 6

/** Vanilla drawErrors: log errors + failed requests merged, newest first. */
export function mergeErrors(logErrs: ErrLine[], reqs: MetricsRequest[]): ErrLine[] {
  const failed: ErrLine[] = reqs
    .filter((r) => r.finish === "error")
    .map((r) => ({
      t: r.time ?? 0,
      what: "request",
      msg: t("ov.errors.requestFailed", { id: r.id ?? "?", path: r.path ?? "" }) + (r.model ? ` · ${r.model}` : ""),
      key: r.id,
    }))
  return [...logErrs, ...failed].sort((a, b) => b.t - a.t).slice(0, ERRMAX)
}

const WHAT_KEY = { server: "ov.errors.what.server", engine: "ov.errors.what.engine", request: "ov.errors.what.request" } as const

export function ErrorsCard({ errs }: { errs: ErrLine[] }) {
  if (!errs.length) return <p className="px-1 py-2 font-mono text-[11px] text-fg-3">{t("ov.errors.none")}</p>
  return (
    <div className="flex min-w-0 flex-col">
      {errs.map((e, i) => (
        <div key={`${e.key ?? "l"}-${i}`} title={e.msg} className="grid grid-cols-[auto_auto_minmax(0,1fr)] items-baseline gap-2 border-b border-border-line/60 px-1 py-1.5 font-mono text-[10.5px] last:border-b-0">
          <time className="text-fg-3 tnum">{clock(e.t * 1000)}</time>
          <Tag tone={e.what === "request" ? "err" : "warn"}>{t(WHAT_KEY[e.what])}</Tag>
          <span className="min-w-0 text-fg [display:-webkit-box] [-webkit-box-orient:vertical] [-webkit-line-clamp:2] [overflow-wrap:anywhere]">{e.msg}</span>
        </div>
      ))}
    </div>
  )
}
