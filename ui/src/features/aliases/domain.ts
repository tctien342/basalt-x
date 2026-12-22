/**
 * The alias registry's domain — the port of serve/web/aliases.js's pure
 * functions plus the narrowed types (verified against
 * serve/engine/lora_library.py aliases()/validate_alias() and
 * serve/api/skills.py). Weight rules live in ../lora/weights (shared with
 * the chat tools); size formatting in ../lora/domain.
 */

import { formatSize, type LoraAdapter } from "@/features/lora/domain"
import { draftWeights } from "@/features/lora/weights"
import { t } from "@/lib/strings"

/* ---- types ---- */

export type DraftSkill = string | { id: string; force: boolean }

export interface AliasRow {
  name: string
  adapters?: string[]
  weights?: Record<string, number>
  display?: string
  purpose?: string
  about?: string
  trigger?: string
  guard?: string
  instructions?: string
  skills?: (string | { id: string; force?: boolean })[]
  status?: string
  hidden?: boolean
  looped?: boolean
  prefill?: string
  routing_mode?: string
  auto_eligible?: string
  defaults?: Record<string, unknown>
  served?: boolean
  /** The protection reason, or null/undefined when editable. */
  protected?: string | null
}

export interface ArenaEntry {
  dev?: number
  total_mib?: number
  [key: string]: unknown
}

export interface AliasesData {
  aliases?: AliasRow[]
  base?: string
  r_cap?: number
  arena?: ArenaEntry[]
}

export interface AliasValidation {
  ok?: boolean
  errors?: string[]
  warnings?: string[]
  packed_rank?: Record<string, number>
  r_cap?: number
  [key: string]: unknown
}

export interface SkillUpdateInfo {
  available?: boolean
  latest?: string | null
  checked_at?: string | number | null
  error?: string | null
}

export interface SkillSource {
  owner?: string
  repo?: string
  skill?: string
  path?: string
  commit?: string
  url?: string
}

export interface SkillFile {
  path?: string
  size?: number
  sha256?: string
}

export interface SkillSub {
  name?: string
  description?: string
  path?: string
}

export interface SkillEntry {
  id: string
  name?: string
  description?: string
  source?: SkillSource
  files?: SkillFile[]
  added?: string
  status?: string
  pack?: string
  bytes?: number
  skill_md_bytes?: number
  sub_skills?: SkillSub[]
  update?: SkillUpdateInfo
  /** Aliases that attach this skill. */
  users?: string[]
}

export interface SkillsData {
  root?: string
  skills?: SkillEntry[]
}

export interface AliasDraft {
  name: string
  adapters: string[]
  weights: Record<string, number>
  display: string
  purpose: string
  about: string
  instructions: string
  skills: DraftSkill[]
  status: "live" | "testing"
  looped: boolean
  editingName: string | null
}

export type AliasDraftBody = {
  name: string
  adapters: string[]
  weights: Record<string, number>
  display: string
  purpose: string
  about: string
  instructions: string
  skills: (string | { id: string; force: boolean })[]
  status: "live" | "testing"
  looped: boolean
}

export const MAX_INSTR = 8000

/** The statuses the test panel offers (testing ones included, though hidden
 *  from /v1/models). */
export const TEST_SERVED = ["live", "testing"] as const

/* ---- pure ports ---- */

const num = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v)

/** The aliases the test panel offers: served by the running engine. */
export function testAliases(rows: AliasRow[] | undefined): AliasRow[] {
  return (rows ?? []).filter((a) => a && a.served && TEST_SERVED.includes((a.status ?? "") as (typeof TEST_SERVED)[number]))
}

/** The base alias used by "compare with base": the registry's base alias,
 *  else the first served alias with no adapters. */
export function baseAlias(rows: AliasRow[] | undefined, base: string | undefined): string {
  if (typeof base === "string" && base) return base
  const r = (rows ?? []).find((a) => a && a.served && !a.hidden && a.status === "live" && (!a.adapters || !a.adapters.length))
  return r ? r.name : ""
}

export const stackSize = (ids: string[] | undefined, map: Record<string, LoraAdapter | undefined>): number =>
  (ids ?? []).reduce((n, id) => n + (map[id]?.engine_bytes ?? map[id]?.engine?.table_bytes ?? 0), 0)

export const rankText = (a: { rank?: number | null } | undefined): string => (a && num(a.rank) ? `r${a.rank}` : "-")

export const targetsText = (a: { targets?: string; kind?: string } | undefined): string => String(a?.targets || a?.kind || "-")

/** "multi · r37 · lm_head×1 · 18.0 MiB" — the picker/chip label. */
export function adapterLabel(a: { id: string } & Partial<LoraAdapter>): string {
  return `${a.id} · ${rankText(a)} · ${targetsText(a)} · ${formatSize(a.engine_bytes ?? a.engine?.table_bytes)}`
}

export function statusLabel(a: { status?: string }): string {
  return a.status === "testing" ? t("aliases.statusTesting") : String(a.status || "-")
}

export function protectedText(a: { protected?: string | null }): string {
  return String(a?.protected || "")
}

export const instrCount = (v: string | null | undefined): number => String(v ?? "").length

/** A skills entry as {id, force} or null (the vanilla normalizeSkill). */
export function normalizeSkill(x: unknown): { id: string; force: boolean } | null {
  if (typeof x === "string") return x ? { id: x, force: false } : null
  if (x && typeof x === "object" && typeof (x as { id?: unknown }).id === "string" && (x as { id: string }).id)
    return { id: (x as { id: string }).id, force: (x as { force?: unknown }).force === true }
  return null
}

/** The draft's skill list: normalised, deduped, force folded into objects. */
export function draftSkillList(list: (string | { id: string; force?: boolean })[] | undefined): (string | { id: string; force: boolean })[] {
  const out: (string | { id: string; force: boolean })[] = []
  const seen = new Set<string>()
  for (const x of list ?? []) {
    const n = normalizeSkill(x)
    if (!n || seen.has(n.id)) continue
    seen.add(n.id)
    out.push(n.force ? { id: n.id, force: true } : n.id)
  }
  return out
}

/** The create/update body: trimmed strings, listed adapters only, weights
 *  ≠ 1.0 only ({} clears), skills deduped, looped a boolean. */
export function draftBody(d: AliasDraft): AliasDraftBody {
  return {
    name: String(d.name || "").trim(),
    adapters: (d.adapters ?? []).slice(),
    weights: draftWeights(d.adapters, d.weights),
    display: String(d.display || "").trim(),
    purpose: String(d.purpose || "").trim(),
    about: String(d.about || "").trim(),
    instructions: String(d.instructions || "").trim(),
    skills: draftSkillList(d.skills),
    status: d.status === "testing" ? "testing" : "live",
    looped: !!d.looped,
  }
}

/** The biggest module rank of a packed_rank map (the OK line), or null. */
export function maxPacked(v: Record<string, number> | undefined): [string, number] | null {
  let best: [string, number] | null = null
  for (const [m, n] of Object.entries(v ?? {})) if (num(n) && (!best || n > best[1])) best = [m, n]
  return best
}

/* ---- skills library ---- */

export const libMap = (library: SkillEntry[] | undefined): Record<string, SkillEntry> => {
  const m: Record<string, SkillEntry> = {}
  for (const e of library ?? []) if (e && e.id) m[e.id] = e
  return m
}

export const skillLabel = (e: SkillEntry | undefined, id: string): string => (e ? String(e.name || id) : String(id || ""))

export interface PackGroup {
  pack: string
  rows: SkillEntry[]
}

/** Library entries grouped by pack ("owner/repo"), rows name-sorted. */
export function packGroups(library: SkillEntry[] | undefined): PackGroup[] {
  const groups = new Map<string, SkillEntry[]>()
  for (const e of library ?? []) {
    if (!e || !e.id) continue
    const pack = e.pack || ""
    if (!groups.has(pack)) groups.set(pack, [])
    groups.get(pack)!.push(e)
  }
  return [...groups.entries()].map(([pack, rows]) => ({
    pack,
    rows: rows.slice().sort((a, b) => String(a.name || a.id).localeCompare(String(b.name || b.id))),
  }))
}

/** The library row's update-state text (vanilla updateText). */
export function updateText(e: SkillEntry | undefined): string {
  const u = e?.update ?? {}
  if (u.error) return t("aliases.skillCheckFailed")
  if (u.available) return t("aliases.skillUpdateAvailable")
  if (u.checked_at) return t("aliases.skillUpToDate")
  return t("aliases.skillNotChecked")
}

export const skillCommitShort = (e: SkillEntry | undefined): string => String(e?.source?.commit || "").slice(0, 8)

/** The library row's meta line: "N files · size · SKILL.md size · subs · commit8". */
export function skillMeta(e: SkillEntry): string {
  const subs = (e.sub_skills ?? []).length
  const parts = [
    t("aliases.skillFiles", { n: (e.files ?? []).length }),
    formatSize(e.bytes ?? 0),
    num(e.skill_md_bytes) ? t("aliases.skillMdSize", { size: formatSize(e.skill_md_bytes) }) : "",
    subs ? t("aliases.skillSubSkills", { n: subs }) : "",
    skillCommitShort(e),
  ].filter(Boolean)
  return parts.join(" · ")
}

/* ---- limits bar ---- */

/** "r cap 1536 · CUDA0 256 MiB · CUDA1 112 MiB" (vanilla drawBar). */
export function limitsText(rCap: number | undefined, arena: ArenaEntry[] | undefined): string {
  const lim: string[] = []
  if (rCap != null) lim.push(t("aliases.rCap", { n: rCap }))
  if (arena?.length) lim.push(arena.map((a) => t("aliases.arena", { dev: String(a.dev ?? ""), mib: String(a.total_mib ?? "") })).join(" · "))
  return lim.join(" · ")
}
