// The Bench panel (plan Task 8, port of serve/web/bench.js's BTBench): the
// rig's four fixtures run from the browser against the loaded model, in the
// FIXED order conv → struct → prose → prefill (the drafter's proposal width
// carries state across requests, so a reordered or single-fixture run is not
// comparable), one pass. Cancel aborts; the result renders as the Share card
// with Run again. The math is bench.ts (pure, tested); this is the panel.
import { useCallback, useEffect, useRef, useState } from "react"
import { IconX } from "@tabler/icons-react"

import { api } from "@/api/client"
import type { ChatCompletionRequest } from "@/api/types"
import { Button } from "@/components/ui/button"
import { t, type StringKey } from "@/lib/strings"

import {
  BENCH_ORDER,
  benchBody,
  benchFmt,
  benchTimings,
  benchRow,
  saveBenchResult,
  type BenchChatResponse,
  type BenchFixture,
  type BenchResult,
  type BenchRow,
} from "./bench"
import type { Rig } from "./modelControls"

type RowState = { state: "pending" } | { state: "running"; t0: number } | { state: "done"; r: BenchRow }

const freshRows = (): Record<BenchFixture, RowState> =>
  Object.fromEntries(BENCH_ORDER.map((id) => [id, { state: "pending" }])) as Record<BenchFixture, RowState>

export function BenchPanel({
  rig,
  onClose,
  onResult,
}: {
  rig: Rig
  onClose(): void
  onResult(result: BenchResult): void
}) {
  const [rows, setRows] = useState<Record<BenchFixture, RowState>>(freshRows)
  const [active, setActive] = useState(false)
  const [msg, setMsg] = useState<{ key: StringKey; params?: Record<string, string | number> } | null>(null)
  const [, setTick] = useState(0)
  const ctlRef = useRef<AbortController | null>(null)
  const dialogRef = useRef<HTMLDivElement>(null)
  const returnTo = useRef<Element | null>(null)
  const runRef = useRef<{ active: boolean }>({ active: false })

  useEffect(() => {
    returnTo.current = document.activeElement
    const id = setTimeout(() => dialogRef.current?.focus(), 0)
    return () => {
      clearTimeout(id)
      if (returnTo.current && document.contains(returnTo.current)) (returnTo.current as HTMLElement).focus()
    }
  }, [])

  // The running rows' timers only: the panel is not rebuilt, so focus and
  // hover survive (vanilla tickRows at 200 ms).
  useEffect(() => {
    if (!active) return
    const id = setInterval(() => setTick((n) => n + 1), 200)
    return () => clearInterval(id)
  }, [active])

  const cancel = useCallback((quiet: boolean) => {
    if (!runRef.current.active) return
    runRef.current.active = false
    ctlRef.current?.abort()
    ctlRef.current = null
    setRows(freshRows())
    setActive(false)
    if (!quiet) setMsg({ key: "bench.cancelled" })
  }, [])

  // Esc closes (vanilla captured it above everything while the panel was up).
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        event.stopPropagation()
        cancel(false)
        onClose()
      }
    }
    document.addEventListener("keydown", onKey, true)
    return () => document.removeEventListener("keydown", onKey, true)
  }, [cancel, onClose])

  async function post(id: BenchFixture, model: string, nonce: number, signal: AbortSignal): Promise<BenchRow> {
    const t0 = performance.now()
    const resp = (await api.chat.completions(benchBody(id, model, nonce) as unknown as ChatCompletionRequest, signal)) as BenchChatResponse | null
    const T = benchTimings(resp, performance.now() - t0)
    if (!T) throw new Error("empty response")
    return benchRow(id, T)
  }

  async function start(): Promise<void> {
    if (!rig.ready) return
    if (rig.busy) {
      setRows(freshRows())
      setMsg({ key: "bench.waitIdle" })
      return
    }
    const ctl = new AbortController()
    ctlRef.current = ctl
    runRef.current = { active: true }
    setActive(true)
    setMsg(null)
    setRows(freshRows())
    const results = {} as Record<BenchFixture, BenchRow>
    try {
      for (const id of BENCH_ORDER) {
        setRows((cur) => ({ ...cur, [id]: { state: "running", t0: performance.now() } }))
        results[id] = await post(id, rig.model, Date.now(), ctl.signal)
        setRows((cur) => ({ ...cur, [id]: { state: "done", r: results[id] } }))
      }
    } catch (error) {
      if (!runRef.current.active) return // cancelled or closed
      runRef.current.active = false
      setActive(false)
      setRows(freshRows())
      setMsg({ key: "bench.failed", params: { msg: error instanceof Error ? error.message : String(error) } })
      return
    }
    runRef.current.active = false
    setActive(false)
    const result: BenchResult = { model: rig.model, gpu: rig.gpu, cpu: rig.cpu, build: rig.build, rows: results, at: Date.now() }
    saveBenchResult(result)
    onResult(result)
  }

  const message = msg
    ? t(msg.key, msg.params)
    : !rig.ready
      ? t("bench.noModel")
      : active
        ? t("bench.measuring")
        : ""

  return (
    <div
      className="glass-scrim"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) {
          cancel(false)
          onClose()
        }
      }}
    >
      <div
        ref={dialogRef}
        role="dialog"
        aria-modal="true"
        aria-label={t("bench.title")}
        tabIndex={-1}
        className="glass-panel corner-bracket w-[min(92vw,470px)] p-4 outline-none"
      >
        <div className="flex items-center justify-between gap-2">
          <h2 className="text-[15px] font-medium text-fg">{t("bench.title")}</h2>
          <button
            type="button"
            onClick={() => {
              cancel(true)
              onClose()
            }}
            aria-label={t("topbar.close")}
            className="rounded p-1 text-fg-3 hover:bg-surface-2 hover:text-fg"
          >
            <IconX className="size-3.5" />
          </button>
        </div>
        <dl className="mt-3 grid grid-cols-[auto_1fr] gap-x-3 gap-y-1 font-mono text-[11px]">
          <dt className="text-fg-3">{t("bench.model")}</dt>
          <dd className="truncate text-fg">{rig.model || "-"}</dd>
          <dt className="text-fg-3">{t("bench.gpu")}</dt>
          <dd className="truncate text-fg">{rig.gpu || "-"}</dd>
        </dl>
        <p className="mt-3 font-mono text-[11px] leading-relaxed text-fg-3">{t("bench.intro")}</p>
        <div className="mt-3 flex flex-col gap-1">
          {BENCH_ORDER.map((id) => (
            <BenchRowView key={id} id={id} row={rows[id]} />
          ))}
        </div>
        <div className="mt-4 flex items-center justify-between gap-3">
          <p role="status" className="min-w-0 flex-1 font-mono text-[11px] text-fg-2">
            {message}
            {Object.values(rows).some((r) => r.state === "done" && r.r.est) && !message
              ? t("bench.wallNote")
              : ""}
          </p>
          {active ? (
            <Button variant="outline" size="sm" onClick={() => cancel(false)}>
              {t("bench.cancel")}
            </Button>
          ) : (
            <Button size="sm" disabled={!rig.ready} aria-disabled={!rig.ready} onClick={() => void start()}>
              {t("bench.run")}
            </Button>
          )}
        </div>
      </div>
    </div>
  )
}

function BenchRowView({ id, row }: { id: BenchFixture; row: RowState }) {
  let value: React.ReactNode
  if (row.state === "running") {
    value = <span className="tnum text-info">{((performance.now() - row.t0) / 1000).toFixed(1)} s</span>
  } else if (row.state === "done") {
    value = (
      <>
        <span className="tnum text-fg">{benchFmt(row.r.tps, id === "prefill" ? 0 : 1)}</span>
        <span className="ml-1 text-fg-3">tok/s</span>
      </>
    )
  } else {
    value = <span className="text-fg-3">{t(`bench.${row.state}` as StringKey)}</span>
  }
  return (
    <div data-id={id} className="flex items-baseline justify-between gap-2 rounded-[7px] border border-border-line bg-surface-2 px-2.5 py-1.5">
      <span className="font-mono text-[11px] text-fg-2">{t(`bench.${id}` as StringKey)}</span>
      <span className="font-mono text-[11px]">{value}</span>
    </div>
  )
}