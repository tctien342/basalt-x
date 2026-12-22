/**
 * The LoRA library's domain — the port of serve/web/lora.js's pure functions
 * plus the narrowed row types the LoRA and Aliases tabs read (the data layer's
 * `LoraAdapterRow` keeps `unknown` heads; these are the fields the console
 * actually shows, verified against serve/engine/lora_library.py describe()).
 *
 * Every row field renders as text — created elements and textContent only,
 * never markup strings (the evil-string tests port that contract).
 */

import { t } from "@/lib/strings"

/* ---- types ---- */

export interface LoraEngineInfo {
  state?: string
  bit?: number | null
  vram_bytes?: number | null
  table_bytes?: number | null
  devices?: number[] | null
  pinned?: boolean
  idle_s?: number | null
  loads?: number | null
  load_ms?: number | null
  wait_ms?: number | null
  last_used?: number | null
}

export interface LoraSourceInfo {
  type?: string | null
  repo?: string | null
  subfolder?: string
  format?: string | null
}

export interface LoraUpdateInfo {
  available?: boolean
  latest?: string | null
  checked_at?: string | number | null
  error?: string | null
}

export interface LoraAdapter {
  id: string
  about?: string | null
  status?: string
  kind?: string
  source?: LoraSourceInfo | null
  targets?: string
  engine_bytes?: number | null
  revision?: string | null
  rank?: number | null
  license?: string | null
  engine?: LoraEngineInfo | null
  aliases?: string[]
  /** Aliases that serve this adapter's NAME:looped form too. */
  looped?: string[]
  update?: LoraUpdateInfo | null
}

export interface LoraOperation {
  kind?: string
  adapter?: string
  state?: string
  step?: string
  steps?: string[]
  error?: string | null
}

export interface LoraListData {
  adapters?: LoraAdapter[]
  operation?: LoraOperation | null
  engine_up?: boolean
  checked_at?: string | number | null
}

export type ChipTone = "plain" | "ok" | "warn" | "err" | "accent" | "weight"

export interface ChipSpec {
  label: string
  tone: ChipTone
}

/* ---- formatting (ports of lora.js's pure helpers) ---- */

const num = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v)

/** 17.7 MiB / 1.20 GiB / 512 KiB — "-" when not a number. */
export function formatSize(bytes: number | null | undefined): string {
  if (!num(bytes)) return "-"
  if (bytes >= 1073741824) return `${(bytes / 1073741824).toFixed(2)} GiB`
  if (bytes >= 1048576) return `${(bytes / 1048576).toFixed(1)} MiB`
  return `${Math.round(bytes / 1024)} KiB`
}

/** The first 8 hex of a revision, "-" when empty. */
export function shortRev(revision: string | null | undefined): string {
  return String(revision || "").slice(0, 8) || "-"
}

/** Engine idle seconds → "3 min ago"; "-" when never or unknown. */
export function agoText(idle: number | null | undefined): string {
  if (!num(idle)) return "-"
  if (idle < 90) return `${Math.round(idle)} s ago`
  if (idle < 5400) return `${Math.round(idle / 60)} min ago`
  if (idle < 129600) return `${Math.round(idle / 3600)} h ago`
  return `${Math.round(idle / 86400)} d ago`
}

/** "repo/subfolder" of an adapter's source; "local" without a repo. */
export function whereText(a: Pick<LoraAdapter, "source">): string {
  if (!a.source || !a.source.repo) return t("lora.local")
  return a.source.subfolder ? `${a.source.repo} · ${a.source.subfolder}` : a.source.repo
}

/* ---- row state ---- */

/** The statuses a "served" view shows (live and testing). */
export const SERVED_STATUSES: readonly string[] = ["live", "testing"]

/** The rows a view shows: "served" (live and testing) or "all" (planned,
 *  removed and rejected too). */
export function visibleRows(rows: LoraAdapter[] | undefined, mode: "served" | "all"): LoraAdapter[] {
  return (rows ?? []).filter((a) => mode === "all" || SERVED_STATUSES.includes(a.status ?? ""))
}

/** The chip of a library status: live ok, testing warn, rejected err. */
export function statusLevel(status: string | undefined): ChipTone {
  if (status === "live") return "ok"
  if (status === "testing") return "warn"
  if (status === "rejected") return "err"
  return "plain"
}

/** The chip of an engine state: loaded ok, unloaded plain, retired warn,
 *  absent/not-served plain. */
export function engineChip(a: LoraAdapter): ChipSpec {
  const s = a.engine?.state
  if (s === "loaded") return { label: t("lora.loaded"), tone: "ok" }
  if (s === "unloaded") return { label: t("lora.unloaded"), tone: "plain" }
  if (s === "retired" || s === "retiring") return { label: t("lora.retired"), tone: "warn" }
  return { label: s === "absent" ? t("lora.absent") : t("lora.notServed"), tone: "plain" }
}

/** Structural on purpose: the api layer's operation head (unknown[] steps,
 *  index signature) and this module's narrowed one both answer it. */
export function isOpRunning(op: { state?: string } | null | undefined): boolean {
  return !!op && op.state === "running"
}

export const canUpdate = (a: LoraAdapter, busy: boolean): boolean =>
  !!a.update?.available && a.kind === "lora" && SERVED_STATUSES.includes(a.status ?? "") && !busy

export const canLoad = (a: LoraAdapter, busy: boolean): boolean =>
  a.kind === "lora" && SERVED_STATUSES.includes(a.status ?? "") && a.engine?.state === "unloaded" && !busy

export const canUnload = (a: LoraAdapter, busy: boolean): boolean =>
  a.kind === "lora" && SERVED_STATUSES.includes(a.status ?? "") && a.engine?.state === "loaded" && !a.engine?.pinned && !busy

/* ---- add form ---- */

export interface AddAdapterFields {
  repo: string
  id: string
  revision?: string
  subfolder?: string
  file?: string
  alias?: string
}

export type AddAdapterBody = Partial<Record<keyof AddAdapterFields, string>>

/** Trim every field, drop the empties (the vanilla addBody). */
export function addFormBody(f: AddAdapterFields): AddAdapterBody {
  const out: AddAdapterBody = {}
  for (const k of ["repo", "id", "revision", "subfolder", "file", "alias"] as const) {
    const v = String(f[k] ?? "").trim()
    if (v) out[k] = v
  }
  return out
}

/* ---- operation strip ---- */

/** "Updating x · asking the HF API" — the strip's one line, port of opLine. */
export function opLine(op: LoraOperation): string {
  const kind = op.kind === "check" ? t("lora.opCheck") : op.kind === "update" ? t("lora.opUpdate", { id: op.adapter ?? "" }) : t("lora.opAdd", { id: op.adapter ?? "" })
  if (op.state === "running") return `${kind} · ${op.step ?? ""}`
  if (op.state === "done") return `${kind} · ${t("lora.opDone")}`
  return `${kind} · ${t("lora.opFailed")}: ${op.error ?? ""}`
}
