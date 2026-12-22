/**
 * Overview tab (plan Task 3) — the whole console in one screen: the KPI row
 * and engine figures, the expert-residency cube with its throughput/VRAM
 * charts, and the GPUs / Slots / Scheduler / Memory detail / Recent errors /
 * Notes cards on glass panels (DESIGN.md §3 composition, owner-signed
 * preview). Behaviour ports from serve/web/basalt-x.js:
 *
 * - one poll loop per feed (Global Constraints): the engine bundle
 *   (metrics+slots, with the models/health catalog refetched on engine-key
 *   change — vanilla catalogKey) and the log stream at the vanilla 1 s, the
 *   notes overview at the contract 15 s; all tab-gated by mount and
 *   visibility-gated by usePoll.
 * - retained readings are labelled stale; missing values are the vanilla dash.
 */
import { useEffect, useRef, useState } from "react"

import type { Health, Metrics, ModelEntry, SlotRow } from "@/api/types"
import { api } from "@/api/client"
import { Panel, Tag } from "./Frame"
import { EngineCard } from "./EngineCard"
import { GpuCard } from "./GpuCard"
import { SlotsCard } from "./SlotsCard"
import { SchedulerCard } from "./SchedulerCard"
import { MemoryCard } from "./MemoryCard"
import { ErrorsCard, mergeErrors, type ErrLine } from "./ErrorsCard"
import { NotesCard, notesProblem } from "./NotesCard"
import { ExpertCube } from "./ExpertCube"
import { DecodeChart, PrefillChart, VramChart } from "./Charts"
import { usePoll } from "@/lib/usePoll"
import { useMediaQuery } from "@/lib/useMediaQuery"
import { useShellState } from "@/shell/shellState"
import { t } from "@/lib/strings"

const EMPTY_METRICS: Metrics = {
  engine: {},
  live: {},
  requests: [],
  best: {},
  experts_map: null,
  gaps: null,
}

interface OverviewData {
  metrics: Metrics
  slots: SlotRow[]
}

interface LogsData {
  lines: { id: number; t: number; src?: string; lvl?: string; msg?: string }[]
  restart: boolean
}

export default function OverviewPage() {
  const reducedMotion = useMediaQuery("(prefers-reduced-motion: reduce)")
  const { setStatus, setCounts } = useShellState()

  /* Engine feed — vanilla pollMetrics: metrics+slots every second, with the
     models/health catalog refetched only when the engine key moves. */
  const catalogRef = useRef<{ key: string; models: ModelEntry[]; health: Health | null }>({ key: "", models: [], health: null })
  const engine = usePoll<OverviewData>("overview-engine", async () => {
    const [metrics, slots] = await Promise.all([api.metrics(), api.slots()])
    const key = `${metrics.engine?.model ?? ""}:${metrics.gaps?.engine_start ?? ""}`
    if (key !== catalogRef.current.key) {
      const [models, health] = await Promise.all([api.models().catch(() => null), api.health().catch(() => null)])
      if (models && health) catalogRef.current = { key, models: models.data ?? [], health }
    }
    return { metrics, slots }
  }, { intervalMs: 1000 })

  /* Log feed — vanilla pollLog: an after-cursor with server-restart reset;
     the error card keeps the accumulated err lines (vanilla noteErrors). */
  const logCursor = useRef(0)
  const [logErrs, setLogErrs] = useState<ErrLine[]>([])
  const logs = usePoll<LogsData>("overview-logs", async () => {
    const r = await api.logs({ after: logCursor.current, limit: 500 })
    if (r.last < logCursor.current) {
      logCursor.current = 0
      return { lines: r.lines, restart: true }
    }
    logCursor.current = r.last
    return { lines: r.lines, restart: false }
  }, { intervalMs: 1000 })

  useEffect(() => {
    const d = logs.data
    if (!d) return
    if (d.restart) {
      setLogErrs([])
      return
    }
    const errs: ErrLine[] = d.lines
      .filter((l) => l.lvl === "err")
      .map((l) => ({ t: l.t, what: l.src === "srv" ? "server" : "engine", msg: l.msg ?? "", key: l.id }))
    if (errs.length) setLogErrs((prev) => [...errs, ...prev].sort((a, b) => b.t - a.t).slice(0, 50))
  }, [logs.data])

  /* Notes feed — the contract's 15 s overview poll, tab-gated by mount. */
  const notes = usePoll("overview-notes", () => api.notes.overview(), { intervalMs: 15_000 })

  const metrics = engine.data?.metrics ?? EMPTY_METRICS
  const slots = engine.data?.slots ?? []
  const catalog = catalogRef.current.models
  const errs = mergeErrors(logErrs, metrics.requests)
  const live = metrics.live ?? {}
  const busy = live.state === "generating" || live.state === "reading"

  /* Fill the shell's status slot (the shell owns the render; Task 8's state
     stream replaces this later). */
  useEffect(() => {
    if (engine.error && !engine.data) setStatus({ state: "offline" })
    else if (engine.data) setStatus({ state: "loaded", detail: engine.data.metrics.engine?.model ?? undefined })
  }, [engine.data, engine.error, setStatus])
  useEffect(() => {
    const live_notes = (notes.data?.stats as { live?: unknown } | undefined)?.live
    if (typeof live_notes === "number") setCounts({ notes: live_notes })
  }, [notes.data, setCounts])

  const stale = engine.stale || (engine.error != null && engine.data != null)

  return (
    <div className="grid min-w-0 gap-3 lg:grid-cols-[minmax(0,7fr)_minmax(0,3fr)]">
      {/* ---- main column ---- */}
      <div className="grid min-w-0 content-start gap-3">
        <Panel
          index="01"
          title={t("ov.engine.title")}
          sub={`${metrics.engine?.model ?? ""}${metrics.engine?.model ? " · " : ""}${stale ? t("ov.stale") : live.state || t("ov.waiting")}`}
          aside={
            stale ? (
              <Tag tone="warn" title={t("ov.offline")}>
                {t("ov.stale")}
              </Tag>
            ) : undefined
          }
        >
          <EngineCard metrics={metrics} slots={slots} catalog={catalog} />
        </Panel>

        <Panel
          index="02"
          title={t("ov.engine.residency")}
          sub={t("ov.engine.residencySub", { n: (metrics.experts_map?.total ?? 0).toLocaleString("en-US") })}
          traffic={busy}
        >
          <div className="grid min-w-0 gap-3.5 lg:grid-cols-[300px_minmax(0,1fr)]">
            <ExpertCube
              expertsMap={metrics.experts_map}
              variants={catalog.map((m) => m.id)}
              base={metrics.engine?.model ?? undefined}
              activeSlots={slots}
              reducedMotion={reducedMotion}
              prefillMode={live.state === "reading"}
              className="min-w-0"
            />
            <div className="grid min-w-0 content-start gap-3">
              <div className="flex h-[170px] min-w-0 flex-col rounded-lg border border-border-line bg-surface-2 p-2.5">
                <DecodeChart history={metrics.history} slotCount={live.slots?.total ?? slots.length ?? 1} />
              </div>
              <div className="flex h-[130px] min-w-0 flex-col rounded-lg border border-border-line bg-surface-2 p-2.5">
                <PrefillChart history={metrics.history} />
              </div>
            </div>
          </div>
        </Panel>

        <Panel index="06" title={t("ov.scheduler.title")} sub={t("ov.scheduler.sub")}>
          <SchedulerCard metrics={metrics} slots={slots} catalog={catalog} />
        </Panel>

        <Panel index="07" title={t("ov.memory.title")}>
          <MemoryCard metrics={metrics} slots={slots} />
        </Panel>
      </div>

      {/* ---- side column ---- */}
      <div className="grid min-w-0 content-start gap-3">
        <Panel index="03" title={t("ov.gpus.title")} sub={t("ov.gpus.last60")}>
          <GpuCard hardware={metrics.hardware} hardwareStatic={metrics.hardware_static} history={metrics.history?.gpus} />
          <div className="mt-3 flex h-[130px] min-w-0 flex-col rounded-lg border border-border-line bg-surface-2 p-2.5">
            <VramChart history={metrics.history} />
          </div>
        </Panel>

        <Panel index="04" title={t("ov.slots.title")}>
          <SlotsCard metrics={metrics} slots={slots} />
        </Panel>

        <Panel index="05" title={t("ov.errors.title")} sub={t("ov.errors.sub")} aside={errs.length ? <Tag tone="muted">{t("ov.errors.newest", { n: errs.length })}</Tag> : undefined}>
          <ErrorsCard errs={errs} />
        </Panel>

        <Panel
          title={t("ov.notes.title")}
          aside={notes.data?.global?.rev != null ? <Tag tone="muted">{t("ov.notes.globalRev", { rev: notes.data.global.rev })}</Tag> : undefined}
        >
          <NotesCard overview={notes.data} problem={notesProblem(notes.error)} />
        </Panel>
      </div>
    </div>
  )
}
