/**
 * Pure ports of serve/web/topbar.js: the model-control math, the bar's state
 * word and the Share/Bench rig figures. No React, no DOM — every branch the
 * vanilla bar had is pinned by modelControls.test.ts, so ModelMenu.tsx stays
 * markup and the rules stay testable here.
 */
import type { Metrics, MetricsLive, MetricsRequest } from "@/api/types"
import { t, type StringKey } from "@/lib/strings"

/** One served model as the state stream reports it (metrics frame `models`). */
export interface StateModel {
  id: string
  status?: { value?: string; error?: string | null } | null
  asleep?: boolean
  /** Parked-in-RAM models carry this; they wake through a load, not a wake. */
  parked_mib?: number | null
  running?: number
  queued?: number
  context_length?: number | null
  basalt?: { gpus?: number; kv?: string; slots?: number; [key: string]: unknown } | null
  architecture?: { input_modalities?: string[] } | null
  [key: string]: unknown
}

/** The `/api/state/stream` frame: the handler's combined metrics snapshot. */
export type StateFrame = Omit<Metrics, "models"> & { models?: StateModel[] }

export type ControlPath = "v1/load" | "v1/unload" | "sleep" | "wake"

/** Row-button kinds from the vanilla markup (`data-act`). */
export type RowAction = "unrow" | "rload" | "rsleep" | "rwake"

export interface PendingControl {
  path: ControlPath
  id: string
  /** The POST answered ok; the next models reading settles the control. */
  ok: boolean
}

export interface FailedControl {
  path: ControlPath
  message: string
  until: number
}

export const isNum = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v)

/* ---- helpers the console and the bench card both read (vanilla topbar.js) ---- */

export const shortGpu = (s: string): string =>
  String(s || "").replace(/^NVIDIA\s+/i, "").replace(/^GeForce\s+/i, "")

export const shortCpu = (s: string): string =>
  String(s || "")
    .replace(/\((R|TM)\)/gi, "")
    .replace(/\s+\d+-Core Processor$/i, "")
    .replace(/\s+CPU\s+@.*$/i, "")
    .replace(/\s+Processor$/i, "")
    .replace(/\s+/g, " ")
    .trim()

/** A context length reads short: 32768 → 32k, 1048576 → 1M. */
export const kt = (n: number): string =>
  n >= 1048576 ? `${+(n / 1048576).toFixed(1)}M` : n >= 1024 ? `${Math.round(n / 1024)}k` : String(n)

/** The engine build for the card: "v0.7.2 · 4503d9a78a" (the commit only when the engine knows it). */
export const buildOf = (e: { version?: string | null; commit?: string | null }): string =>
  [
    e.version ? (/^v/.test(String(e.version)) ? String(e.version) : `v${e.version}`) : "",
    e.commit && e.commit !== "unknown" ? String(e.commit) : "",
  ]
    .filter(Boolean)
    .join(" · ")

/* ---- prompt reads: a request that read at least MIN_READ new tokens has a
   read rate worth showing; the headline, the best and its fallback share the rule ---- */

export const MIN_READ = 512

interface ReadShape {
  prompt_tokens?: number | null
  reused?: number | null
  prompt_ms?: number | null
}

export const readOf = (x: ReadShape): number => (x.prompt_tokens || 0) - (x.reused || 0)
export const realRead = (x: ReadShape): boolean => (x.prompt_ms || 0) > 0 && readOf(x) >= MIN_READ
export const readRate = (x: ReadShape): number => readOf(x) / ((x.prompt_ms || 0) / 1000)

export interface BestRead {
  tok_s: number
  id?: string
  read_tokens?: number
  time?: number
  recent?: boolean
}

/** The server's best prefill; without one, the fastest real read among the listed requests. */
export function bestRead(best: { prefill?: BestRead | null } | null, reqs: MetricsRequest[]): BestRead | null {
  const pre = best?.prefill
  if (pre) return pre
  const listed = reqs as (ReadShape & { id?: string; time?: number })[]
  const top = listed.filter(realRead).sort((a, b) => readRate(b) - readRate(a))[0]
  return top
    ? { tok_s: readRate(top), id: top.id, read_tokens: readOf(top), time: top.time, recent: true }
    : null
}

/* ---- the model control ---- */

/** One POST per click; the control says so until the models list shows it took. */
export const ACT: Record<ControlPath, [StringKey, StringKey]> = {
  "v1/load": ["ui.loadingEllipsis", "ui.loadFailed"],
  "v1/unload": ["ui.unloading", "ui.unloadFailed"],
  sleep: ["ui.goingToSleep", "ui.sleepFailed"],
  wake: ["ui.wakingUp", "ui.wakeFailed"],
}

/** Whether the models list shows the pending action took (vanilla `settle`). */
export function settleTook(pending: PendingControl, models: StateModel[]): boolean {
  const m = models.find((x) => x.id === pending.id)
  const v = m?.status?.value ?? null
  return pending.path === "v1/unload"
    ? v !== "loaded"
    : pending.path === "sleep"
      ? v === "loaded" && !!m?.asleep
      : pending.path === "wake"
        ? v === "loaded" && !m?.asleep
        : v === "loading" || (v === "loaded" && !m?.asleep)
}

/** Which control a row icon takes; a parked model wakes through a load. */
export function controlPathFor(act: RowAction, m: StateModel): ControlPath {
  return act === "unrow" ? "v1/unload" : act === "rload" || m.parked_mib != null ? "v1/load" : act === "rsleep" ? "sleep" : "wake"
}

/** Whether a model has a request running or waiting (vanilla `rowBusy`). */
export function rowBusy(m: StateModel, live: MetricsLive & { queued?: number; model?: string }): boolean {
  if (typeof m.running === "number") return m.running > 0 || (m.queued ?? 0) > 0
  return m.id === live.model && (live.state === "reading" || live.state === "generating" || (live.queued ?? 0) > 0)
}

export interface RowButtons {
  act: RowAction
  /** Orange (on) while its state holds. */
  on: boolean
  off: boolean
  title: string
}

export interface RowViewInput {
  busy?: boolean
  live?: MetricsLive
  pending?: PendingControl | null
}

/** A model row's two icon buttons with their on/off/title states (vanilla `rowView`). */
export function rowView(m: StateModel, v: RowViewInput): { power: RowButtons; sleep: RowButtons } {
  const st = m.status?.value ?? ""
  const loaded = st === "loaded"
  const asleep = loaded && !!m.asleep
  const pend = v.pending && v.pending.id === m.id ? v.pending.path : null
  const held = !!v.busy
  const busy = loaded && rowBusy(m, (v.live ?? {}) as MetricsLive & { queued?: number })
  const why = busy ? t("models.requestRunningOrQueued") : ""
  const word = (path: ControlPath, label: string) => (pend === path ? t(ACT[path][0]) : label)
  const power: RowButtons = loaded
    ? { act: "unrow", on: true, off: held || busy, title: why || word("v1/unload", t("topbar.unload")) }
    : {
        act: "rload",
        on: false,
        off: held || !(st === "unloaded" || (st === "failed" && !m.status?.error)),
        title: st === "loading" ? t("ui.loading") : word("v1/load", t("ui.load")),
      }
  const sleep: RowButtons = asleep
    ? {
        act: "rwake",
        on: true,
        off: held || busy,
        title: why || (pend === "v1/load" || pend === "wake" ? t(ACT.wake[0]) : t("topbar.wakeModel")),
      }
    : {
        act: "rsleep",
        on: false,
        off: held || !loaded || busy,
        title: loaded ? why || word("sleep", t("topbar.sleepModel")) : t("topbar.sleepModel"),
      }
  return { power, sleep }
}

/** A model's status word as the menu row shows it (vanilla `rowWord`). */
export function rowWord(m: StateModel): string {
  if (m.asleep && m.status?.value === "loaded") return t("ui.asleep")
  const words: Record<string, StringKey> = {
    loaded: "ui.loaded",
    unloaded: "ui.load",
    loading: "ui.loading",
    failed: "ui.failed",
    starting: "ui.checking",
  }
  const value = m.status?.value ?? ""
  const key = words[value]
  return key ? t(key) : value
}

/* ---- what the model button itself shows (vanilla `view`) ---- */

export interface BarView {
  name: string
  word: string
  /** The state class the vanilla bar tagged the word with (offline/loading/idle/online). */
  s: string
  tip: string
  icon: "" | "ready" | "zzz"
  models: StateModel[]
  live: MetricsLive
  busy: boolean
  /** Every model parked or failed: nothing to run against. */
  none: boolean
  /** No frame: the server is offline or locked. */
  off: boolean
  count: number
}

export interface BarViewInput {
  frame: StateFrame | null
  locked: boolean
  /** The stream has answered at least once (vanilla `seen`). */
  seen: boolean
  pending?: PendingControl | null
  failed?: FailedControl | null
  now: number
  lastName?: string
}

export function barView(input: BarViewInput): BarView {
  const { frame, locked, seen, pending = null, failed = null, now, lastName = "" } = input
  if (!frame) {
    return {
      name: lastName,
      word: locked ? t("ui.locked") : seen ? t("ui.offline") : t("ui.connecting"),
      s: locked || seen ? "offline" : "idle",
      tip: "",
      icon: "",
      models: [],
      live: {},
      busy: false,
      none: false,
      off: true,
      count: 0,
    }
  }
  const live = frame.live ?? {}
  const eng = frame.engine ?? {}
  const models = frame.models ?? []
  const ld = live.state === "loading" ? (live.load ?? null) : null
  const weights = ld && ld.kind !== "wake"
  const up = frame.startup?.state === "starting" ? frame.startup : null
  const none =
    models.length > 0 &&
    !models.some((m) => (m.status?.value === "loaded" && m.parked_mib == null) || m.status?.value === "loading")
  const busy = models.some((m) => m.status?.value === "loading" || m.status?.value === "starting") || !!pending
  const name = (models.find((m) => m.status?.value === "loading") ?? {}).id ?? eng.model ?? ""
  const expired = failed && now > failed.until ? null : failed
  let word = ""
  let s = ""
  let tip = ""
  let icon: BarView["icon"] = ""
  if (expired) {
    const f = t(ACT[expired.path][1])
    word = f
    s = "offline"
    tip = `${f}: ${expired.message}`
  } else if (pending?.path === "v1/load") {
    word = t("ui.loading")
    s = "loading"
  } else if (up) {
    word = t("ui.checking")
    s = "loading"
    tip = t("ui.checkingModelsLine", { checked: up.checked ?? 0, total: up.total ?? 0 })
  } else if (weights) {
    word = isNum(ld?.percent) ? `${ld.percent}%` : t("ui.loading")
    s = "loading"
  } else if (ld) {
    word = t("ui.wakingUp")
    s = "loading"
  } else if (none) {
    if (models.some((m) => m.status?.value === "failed")) {
      word = t("ui.loadFailed")
      s = "offline"
    }
  } else if (live.state === "asleep" && !models.some((m) => m.status?.value === "loaded" && !m.asleep)) {
    // asleep while no loaded model is awake: the shown one may sleep beside another that serves
    word = t("ui.asleep")
    s = "idle"
    icon = "zzz"
  } else {
    // ready: the picker's outline turns green (the word stays as its label)
    word = t("topbar.ready")
    s = "online"
    icon = "ready"
  }
  const refused = (frame.startup?.failed ?? []) as { model?: string; error?: string }[]
  if (refused.length) tip = refused.map((f) => `${f.model}: ${f.error}`).join("\n")
  // two or more loaded (a model parked in RAM is not): the bar counts them instead of naming one
  const n = models.filter((m) => m.status?.value === "loaded" && m.parked_mib == null).length
  return {
    name: none ? "" : n > 1 ? t("topbar.modelsLoaded", { n }) : name,
    word,
    s,
    tip,
    icon,
    models,
    live,
    busy,
    none,
    off: false,
    count: live.slots?.active ?? 0,
  }
}

/* ---- what the Bench panel and the Share card show (vanilla `rig`/`shareData`) ---- */

export interface Rig {
  model: string
  /** A model loaded and awake to run against. */
  ready: boolean
  /** A request reading, generating or waiting. */
  busy: boolean
  gpu: string
  cpu: string
  build: string
}

export function rigOf(frame: StateFrame | null): Rig {
  const st = frame?.hardware_static ?? {}
  const hw = frame?.hardware ?? {}
  const live = frame?.live ?? {}
  const eng = frame?.engine ?? {}
  const gpu = (st.gpus ?? []).map((g) => shortGpu(g.name ?? "")).filter(Boolean).join(" + ")
  const ram = isNum(hw.ram_total) && hw.ram_total > 0 ? `${Math.round(hw.ram_total / 1024 ** 3)} GB RAM` : ""
  const cpu = [shortCpu(st.cpu_name ?? ""), ram].filter(Boolean).join("  /  ")
  const m = (frame?.models ?? []).find((x) => x.status?.value === "loaded" && !x.asleep)
  const busy =
    live.state === "reading" ||
    live.state === "generating" ||
    live.state === "loading" ||
    (live.queued ?? 0) > 0 ||
    ((live.slots?.active ?? 0) > 0)
  return { model: m?.id ?? "", ready: !!m && live.state !== "asleep", busy, gpu, cpu, build: buildOf(eng as { version?: string | null; commit?: string | null }) }
}

export interface ShareBest {
  model: string
  dec: number | null
  pre: number | null
  gpu: string
  cpu: string
  build: string
}

/** The Share card's figures: the state's best decode and best prefill since the server started. */
export function shareDataOf(frame: StateFrame | null): ShareBest | null {
  if (!frame || !frame.live) return null
  const best = (frame.best ?? {}) as { decode?: { tok_s?: number } | null; prefill?: BestRead | null }
  const dec = best.decode
  const pre = bestRead(best, frame.requests ?? [])
  if (!(dec && isNum(dec.tok_s)) && !(pre && isNum(pre.tok_s))) return null
  const r = rigOf(frame)
  return {
    model: frame.engine?.model ?? "",
    dec: dec && isNum(dec.tok_s) ? Math.round(dec.tok_s) : null,
    pre: pre && isNum(pre.tok_s) ? Math.round(pre.tok_s) : null,
    gpu: r.gpu,
    cpu: r.cpu,
    build: r.build,
  }
}