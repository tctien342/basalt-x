// The API Monitor's request list: the All/Active/Errors filter over the
// in-memory request log, the search box, the rows and the footer (what is
// kept, what is in flight, the shortcut hints, Clear all). Behavioural port of
// serve/web/monitor.js's list half + serve/web/index.html's view-monitor markup.
import { type RefObject } from "react"

import type { MonitorRequestRecord } from "@/api/types"
import { t } from "@/lib/strings"

import {
  filterCounts,
  fmtClock,
  fmtSec,
  requestCounts,
  wallclock,
  type MonitorFilter,
} from "./monitorModel"
import { StateChip } from "./MonitorChips"

const FILTERS: readonly MonitorFilter[] = ["all", "active", "error"]

const filterLabel = (f: MonitorFilter): string =>
  f === "all" ? t("static.monitor.all") : f === "active" ? t("static.monitor.active") : t("static.monitor.errors")

function footText(
  connecting: boolean,
  error: unknown,
  records: readonly MonitorRequestRecord[],
  capacity: number | null,
  inFlight: number,
): string {
  if (error != null) return error instanceof Error ? error.message : String(error)
  if (connecting) return t("ui.connecting")
  const n = records.length
  const total = capacity ?? 0
  return inFlight > 0
    ? t("monitor.footer.lineInFlight", { n, total, inFlight })
    : t("monitor.footer.line", { n, total })
}

/** clock · model (only while two or more models are loaded) · HTTP x / tok/s. */
function rowMeta(r: MonitorRequestRecord, nameModel: boolean): string {
  const c = requestCounts(r)
  const parts: string[] = []
  if (r.started_at != null) parts.push(fmtClock(r.started_at))
  if (nameModel && r.model) parts.push(r.model)
  if (r.state === "error") {
    parts.push(t("monitor.row.http", { status: r.http_status != null ? String(r.http_status) : "–" }))
  } else if (c.rate != null) {
    parts.push(`${Math.round(c.rate)} tok/s`)
  }
  return parts.join(" · ")
}

export interface RequestListProps {
  records: readonly MonitorRequestRecord[]
  /** The filtered rows the page computes (j/k move over this list). */
  shown: readonly MonitorRequestRecord[]
  query: string
  onQuery(query: string): void
  filter: MonitorFilter
  onFilter(filter: MonitorFilter): void
  selected: string | null
  onSelect(id: string): void
  /** Loaded model ids — a row names its model only while two or more are loaded. */
  loadedModels: readonly string[]
  connecting: boolean
  error?: unknown
  capacity: number | null
  inFlight: number
  searchRef: RefObject<HTMLInputElement | null>
  listRef?: RefObject<HTMLDivElement | null>
  onClear(): void
}

export function RequestList({
  records,
  shown,
  query,
  onQuery,
  filter,
  onFilter,
  selected,
  onSelect,
  loadedModels,
  connecting,
  error,
  capacity,
  inFlight,
  searchRef,
  listRef,
  onClear,
}: RequestListProps) {
  const counts = filterCounts(records)
  const nameModel = loadedModels.length >= 2
  return (
    <section className="glass-panel corner-bracket mon-card mon-idx" aria-label={t("static.monitor.requests")}>
      <div className="mon-hd">
        <b>{t("static.monitor.requests")}</b>
        <span className="mon-foot-note">{footText(connecting, error, records, capacity, inFlight)}</span>
      </div>

      <div className="mon-filters">
        <input
          ref={searchRef}
          type="search"
          autoComplete="off"
          value={query}
          aria-label={t("static.monitor.filterRequests")}
          placeholder={t("static.monitor.filterByIdPath")}
          onChange={(event) => onQuery(event.target.value)}
        />
        <div className="mon-seg" role="group" aria-label={t("static.monitor.show")}>
          {FILTERS.map((f) => (
            <button
              key={f}
              type="button"
              data-f={f}
              aria-pressed={filter === f}
              onClick={() => onFilter(f)}
            >
              {filterLabel(f)}
              {counts[f] > 0 ? <em className="tnum">{counts[f]}</em> : null}
            </button>
          ))}
        </div>
      </div>

      <div className="mon-list" ref={listRef} role="listbox" aria-label={t("static.monitor.requests")}>
        {shown.length === 0 ? (
          <p className="mon-none">
            {records.length > 0 ? t("monitor.index.noRequestMatches") : t("monitor.index.noRequestsYet")}
          </p>
        ) : (
          shown.map((r) => {
            const id = String(r.id ?? "")
            return (
              <button
                key={id}
                type="button"
                className="mon-row"
                role="option"
                data-id={id}
                aria-selected={id === selected}
                onClick={() => onSelect(id)}
              >
                <span className="ep">{r.path ?? ""}</span>
                <span className="r">
                  {r.state === "completed" ? (fmtSec(wallclock(r)) ?? "–") : <StateChip state={r.state} httpStatus={r.http_status} />}
                </span>
                <span className="meta">{rowMeta(r, nameModel)}</span>
              </button>
            )
          })
        )}
      </div>

      <div className="mon-foot">
        <span className="mon-keys">
          <b>j</b> <b>k</b> {t("static.monitor.move")} · <b>1</b>–<b>4</b> {t("static.monitor.tabs")} · <b>c</b>{" "}
          {t("static.monitor.copyHint")} · <b>/</b> {t("static.monitor.find")}
        </span>
        <button type="button" className="mon-clear" onClick={onClear}>
          {t("static.monitor.clearAll")}
        </button>
      </div>
    </section>
  )
}
