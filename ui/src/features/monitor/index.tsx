// The API Monitor tab (plan Task 4): request list + All/Active/Errors filter,
// the request reader, the server log stream — one page, three panels.
// Behavioural port of serve/web/monitor.js; the polling contract comes from
// usePoll (0.7–2 s shown / 10 s hidden), the in-flight count rides the tab
// badge, and j/k/1–4/c//Escape live in useShortcuts (never in a field).
import { useCallback, useEffect, useMemo, useRef, useState } from "react"

import { api } from "@/api/client"
import { useMediaQuery } from "@/lib/useMediaQuery"
import { t } from "@/lib/strings"
import { DEFAULT_INTERVAL_MS, usePoll } from "@/lib/usePoll"
import { useShellState } from "@/shell/shellState"
import { useShortcuts } from "@/lib/useShortcuts"

import "./monitor.css"

import { RequestList } from "./RequestList"
import { RequestReader } from "./RequestReader"
import { ServerLog } from "./ServerLog"
import {
  copyToClipboard,
  copyableText,
  filterRecords,
  isLive,
  type MonitorFilter,
  type ReaderView,
} from "./monitorModel"

const PHONE_QUERY = "(max-width: 720px)"

export default function MonitorPage() {
  const { setCounts } = useShellState()
  const phone = useMediaQuery(PHONE_QUERY)

  const [query, setQuery] = useState("")
  const [filter, setFilter] = useState<MonitorFilter>("all")
  const [selected, setSelected] = useState<string | null>(null)
  const [view, setView] = useState<ReaderView>("read")
  const [readerOpen, setReaderOpen] = useState(false)
  const [copyLabel, setCopyLabel] = useState(() => t("monitor.copy"))
  const [clearError, setClearError] = useState<unknown>(undefined)
  const searchRef = useRef<HTMLInputElement | null>(null)
  const listRef = useRef<HTMLDivElement | null>(null)
  const pickedRef = useRef(false)
  const copyTimer = useRef<ReturnType<typeof setTimeout> | null>(null)

  /* ---- the request feed (monitor: 0.7–2 s shown / 10 s hidden; live rows speed it up) ---- */
  const liveCountRef = useRef(0)
  const monitorPoll = usePoll("monitor", async () => {
    const data = await api.monitor()
    liveCountRef.current = (data?.requests ?? []).filter(isLive).length
    return data
  }, {
    pollWhenHidden: true,
    intervalMs: ({ visible }) => (visible ? (liveCountRef.current > 0 ? 700 : 2000) : 10_000),
  })
  const records = useMemo(() => monitorPoll.data?.requests ?? [], [monitorPoll.data])

  // The engine model + the loaded models: the variant badge split base and the
  // list's two-model naming rule. The metrics feed is overview's resource —
  // one loop, the plan's 15 s cadence.
  const metricsPoll = usePoll("metrics", () => api.metrics(), { intervalMs: DEFAULT_INTERVAL_MS })
  const modelBase = metricsPoll.data?.engine?.model ?? ""
  const loadedModels = useMemo(
    () =>
      (metricsPoll.data?.models ?? [])
        .filter((m) => m.status?.value == null || m.status.value === "loaded")
        .map((m) => m.id),
    [metricsPoll.data],
  )

  // The in-flight count on the tab badge (DESIGN.md §3; vanilla #tab-count-monitor).
  const inFlight = monitorPoll.data?.in_flight ?? 0
  useEffect(() => {
    setCounts({ monitor: inFlight })
  }, [inFlight, setCounts])

  /* ---- the reader's detail feed: one resource, the selection is its key ---- */
  const detailPoll = usePoll(
    "monitor-detail",
    () => (selected == null ? Promise.resolve(null) : api.monitorDetail(selected)),
    { key: selected ?? undefined, active: selected != null },
  )
  // Only the selection's own detail renders — a superseded response never shows.
  const detail =
    detailPoll.data != null && String(detailPoll.data.id ?? "") === selected ? detailPoll.data : undefined

  // A failed detail pull clears the selection (vanilla pull()'s catch).
  const handledDetailError = useRef<unknown>(undefined)
  useEffect(() => {
    if (detailPoll.error != null && detailPoll.error !== handledDetailError.current) {
      handledDetailError.current = detailPoll.error
      setSelected(null)
    }
  }, [detailPoll.error])

  // The newest request opens once on a wide screen; a selection that leaves the
  // list clears (vanilla refresh()).
  useEffect(() => {
    if (!pickedRef.current && records.length > 0 && !phone) {
      pickedRef.current = true
      const first = records[0]?.id
      if (first != null) setSelected(String(first))
    }
    if (selected != null && records.length > 0 && !records.some((r) => String(r.id) === selected)) {
      setSelected(null)
    }
  }, [records, phone, selected])

  // A live detail refreshes with the list (vanilla: pull() on every refresh cycle).
  useEffect(() => {
    const d = detailPoll.data
    if (selected != null && d != null && isLive(d)) detailPoll.refresh()
    // Deps: the list feed is the refresh cycle; the closure above is fresh per run.
  }, [monitorPoll.data])

  // Shown again: refresh at once (vanilla visibilitychange → refresh()).
  useEffect(() => {
    const onVisibility = () => {
      if (!document.hidden) monitorPoll.refresh()
    }
    document.addEventListener("visibilitychange", onVisibility)
    return () => document.removeEventListener("visibilitychange", onVisibility)
  }, [monitorPoll.refresh])

  /* ---- selection ---- */
  const shown = useMemo(() => filterRecords(records, { query, filter }), [records, query, filter])

  useEffect(() => {
    if (selected == null) return
    const el = listRef.current?.querySelector(`[data-id="${selected.replace(/"/g, '\\"')}"]`)
    el?.scrollIntoView({ block: "nearest" })
  }, [selected])

  const move = useCallback(
    (step: number) => {
      if (shown.length === 0) return
      const i = shown.findIndex((r) => String(r.id) === selected)
      const next = shown[Math.max(0, Math.min(shown.length - 1, i < 0 ? 0 : i + step))]
      const id = next?.id
      if (id != null) setSelected(String(id))
    },
    [shown, selected],
  )

  const doCopy = useCallback(() => {
    if (detail == null) return
    const text = copyableText(detail, view)
    void copyToClipboard(text).then((ok) => {
      setCopyLabel(ok ? t("monitor.copied") : t("monitor.selectTextToCopy"))
      if (copyTimer.current !== null) clearTimeout(copyTimer.current)
      copyTimer.current = setTimeout(() => setCopyLabel(t("monitor.copy")), 1500)
    })
  }, [detail, view])

  const clearAll = useCallback(() => {
    setClearError(undefined)
    setSelected(null)
    api.control
      .monitorClear()
      .then(() => monitorPoll.refresh())
      .catch((err: unknown) => setClearError(err))
  }, [monitorPoll])

  /* ---- shortcuts: active only on this tab, never in a field (useShortcuts) ---- */
  useShortcuts({
    j: (event) => {
      event.preventDefault()
      move(1)
    },
    k: (event) => {
      event.preventDefault()
      move(-1)
    },
    ArrowDown: (event) => {
      event.preventDefault()
      move(1)
    },
    ArrowUp: (event) => {
      event.preventDefault()
      move(-1)
    },
    "1": () => setView("read"),
    "2": () => setView("tools"),
    "3": () => setView("input"),
    "4": () => setView("response"),
    c: () => doCopy(),
    "/": (event) => {
      event.preventDefault()
      searchRef.current?.focus()
    },
    Escape: () => setReaderOpen(false),
  })

  const listError = clearError ?? monitorPoll.error
  const connecting = monitorPoll.data == null && monitorPoll.error == null

  return (
    <div className="mon">
      {/* The tabpanel's accessible name (the routing tests and
          screen readers key on it; the tab itself carries the visible label). */}
      <h2 className="sr-only">{t("shell.tab.monitor")}</h2>
      <RequestList
        records={records}
        shown={shown}
        query={query}
        onQuery={setQuery}
        filter={filter}
        onFilter={setFilter}
        selected={selected}
        onSelect={(id) => {
          setSelected(id)
          setReaderOpen(true)
        }}
        loadedModels={loadedModels}
        connecting={connecting}
        error={listError}
        capacity={monitorPoll.data?.capacity ?? null}
        inFlight={inFlight}
        searchRef={searchRef}
        listRef={listRef}
        onClear={clearAll}
      />
      <RequestReader
        detail={detail}
        emptyHint={records.length > 0 && !phone}
        view={view}
        onView={setView}
        copyLabel={copyLabel}
        onCopy={doCopy}
        phone={phone}
        open={readerOpen}
        onBack={() => setReaderOpen(false)}
        modelBase={modelBase}
      />
      <ServerLog />
    </div>
  )
}
