/**
 * Overview readings — the pure derivations behind the KPI row and cards,
 * ported from serve/web/basalt-x.js (stateWord, cacheChip, drawHero,
 * drawVram, prefixHit, slotDecodeMode, visionBadge). Every tile carries its
 * unit and scope; missing values are the vanilla dash ("-" / "—").
 */
import type { ConversationCache, Metrics, MetricsLive, MetricsRequest, SlotRow } from "@/api/types"
import type { StringKey } from "@/lib/strings"
import { t } from "@/lib/strings"

import { fmt, gib, reading, slotDecodeMode } from "./format"

const num = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v)

export interface KpiMeter {
  fraction: number | null
  level?: "" | "warn" | "err"
  mark?: number | null
  label?: string
}

export interface KpiTile {
  key: string
  label: string
  value: string
  unit?: string
  /** The scope caption line (vanilla .kpi .s): what the number covers. */
  scope?: string
  /** Hover detail (vanilla title attributes). */
  title?: string
  meter?: KpiMeter
  /** The state tile: accent square + word (never colour alone). */
  accent?: boolean
  tone?: "ok" | "info" | "warn" | "err" | "muted"
  idle?: boolean
}

/* ---------- engine state (vanilla setState/stateWord) ---------- */

/** The state word, annotated by the phase: exactly one running request (with several, one request's phase would stand for all). */
export function stateWord(live: MetricsLive, name: string): [string, string] {
  const p = live.phase
  if (live.state !== "generating" || live.slots?.active !== 1 || !p) return [name, ""]
  if (p === "thinking") return ["Thinking", ""]
  if (p === "answering") return ["Answering", ""]
  if (p.startsWith("writing a tool call") || p === "tool call complete")
    return ["Tool call", p.replace(/^writing a tool call: /, "Tool call: ")]
  return [name, ""]
}

export function engineStateTile(m: Metrics): KpiTile {
  const live = m.live ?? {}
  const models = m.models ?? []
  const state = live.state || "idle"
  const name = state[0].toUpperCase() + state.slice(1)
  const ld = state === "loading" ? live.load ?? null : null
  const weights = ld && ld.kind !== "wake"
  const none = models.length > 0 && !models.some((x) => x.status?.value === "loaded" || x.status?.value === "loading")
  const [word, tip] = stateWord(live, name)
  const value = weights
    ? "Loading"
    : ld
      ? "Waking up"
      : (live.queued ?? 0) > 0
        ? `${name} · ${live.queued} queued`
        : none
          ? models.some((x) => x.status?.value === "failed")
            ? "Load failed"
            : "No model"
          : word
  const pct = weights && num(ld.percent) ? ld.percent : null
  const tone =
    state === "generating" || state === "reading"
      ? "ok"
      : state === "loading"
        ? "info"
        : state === "unloaded" || state === "asleep"
          ? "muted"
          : "ok"
  return {
    key: "state",
    label: t("ov.kpi.state"),
    value,
    scope: m.engine?.model ?? undefined,
    title: tip || undefined,
    meter: pct === null ? undefined : { fraction: pct / 100, label: `${pct}%` },
    accent: true,
    tone,
  }
}

/* ---------- decode / prefill (vanilla drawHero) ---------- */

export function decodeTile(m: Metrics, slots: SlotRow[]): KpiTile {
  const live = m.live ?? {}
  const reqs = m.requests ?? []
  const generating = live.state === "generating"
  const rd = reqs.find((x) => num(x.decode_tok_s))
  const last = rd?.decode_tok_s ?? null
  const liveDec = generating && num(live.tok_s)
  const dec = liveDec ? live.tok_s : last
  const running = slots.filter((s) => s.is_processing)
  const multi = (live.slots?.total ?? 1) > 1
  const mode = liveDec && running.length === 1 ? slotDecodeMode(running[0]) : ""
  const best = m.best?.decode
  const label = liveDec
    ? mode
      ? `Decode · ${mode}`
      : multi
        ? t("ov.kpi.decodeAllSlots")
        : t("ov.kpi.decode")
    : last != null
      ? t("ov.kpi.decodeLastRequest")
      : t("ov.kpi.decode")
  return {
    key: "decode",
    label,
    value: num(dec) ? dec.toFixed(1) : "-",
    unit: t("ov.kpi.tokS"),
    scope: liveDec ? `${running.length} slot${running.length === 1 ? "" : "s"}${mode ? ` · ${mode}` : ""}` : last != null ? t("ov.kpi.lastRequest") : undefined,
    title: best
      ? `Best eligible decode this worker: ${best.id}, ${fmt(best.output_tokens)} tokens, ${best.time ? new Date(best.time * 1000).toLocaleTimeString() : "-"}`
      : undefined,
    idle: !liveDec,
  }
}

export function prefillTile(m: Metrics): KpiTile {
  const live = m.live ?? {}
  const reqs = m.requests ?? []
  const readOf = (r: MetricsRequest) => (num(r.prompt_tokens) && num(r.reused) ? Math.max(0, r.prompt_tokens - r.reused) : null)
  const rp = reqs.find((x) => num(x.prompt_ms) && x.prompt_ms > 0 && (readOf(x) ?? 0) > 0)
  const lastPre = rp && num(rp.prompt_ms) ? (readOf(rp) as number) / (rp.prompt_ms / 1000) : null
  const livePre = live.state === "reading" && num(live.prefill_tok_s_mean) && live.prefill_tok_s_mean > 0
  const pre = livePre ? live.prefill_tok_s_mean : lastPre
  const best = m.best?.prefill
  return {
    key: "prefill",
    label: livePre ? t("ov.kpi.prefill") : lastPre != null ? t("ov.kpi.prefillLastRequest") : t("ov.kpi.prefill"),
    value: num(pre) ? fmt(pre) : "-",
    unit: t("ov.kpi.tokS"),
    scope:
      rp && num(rp.prompt_tokens)
        ? `${fmt(rp.prompt_tokens)} tok${num(rp.prompt_ms) ? ` in ${(rp.prompt_ms / 1000).toFixed(2)} s` : ""}`
        : undefined,
    title: best
      ? `Best eligible prompt read this worker: ${best.id}, ${fmt(best.read_tokens)} tokens read, ${best.time ? new Date(best.time * 1000).toLocaleTimeString() : "-"}`
      : undefined,
    idle: !livePre,
  }
}

/* ---------- slots + conversation-cache chip (vanilla tuner-slots / cacheChip) ---------- */

export interface CacheChip {
  text: string
  title: string
}

/** One chip in the Slots footer, only when something is cached; the rest is its tooltip. */
export function cacheChip(conv: ConversationCache | null | undefined, live: MetricsLive): CacheChip | null {
  if (["unloaded", "asleep", "loading"].includes(live.state ?? "") || !conv || !num(conv.parked) || conv.parked < 1) return null
  const tip = [
    t("ov.kpi.conversationsCached", { n: conv.parked, gib: gib(conv.bytes) }),
    num(conv.evictions) ? t("ov.kpi.evicted", { n: conv.evictions }) : "",
    num(conv.restored)
      ? num(conv.restored_ms)
        ? t("ov.kpi.restoredMs", { n: fmt(conv.restored), ms: Math.round(conv.restored_ms) })
        : t("ov.kpi.restored", { n: fmt(conv.restored) })
      : "",
  ]
    .filter(Boolean)
    .join("\n")
  return { text: t("ov.kpi.convCached", { n: conv.parked, s: conv.parked === 1 ? "" : "s", gib: gib(conv.bytes) }), title: tip }
}

export function slotsTile(m: Metrics): KpiTile {
  const live = m.live ?? {}
  const counts = live.slots ?? {}
  const chip = cacheChip(m.conversation, live)
  return {
    key: "slots",
    label: t("ov.kpi.slots"),
    value: num(counts.active) && num(counts.total) ? `${counts.active}/${counts.total}` : "—",
    scope: `${t("ov.kpi.queued")} ${reading(counts.queue_depth)}${chip ? ` · ${chip.text}` : ""}`,
    title: chip?.title,
  }
}

/* ---------- prefix hit (vanilla pre-hit / pre-last) ---------- */

export function prefixTile(m: Metrics): KpiTile {
  const r = (m.requests ?? [])[0]
  const hit = r && num(r.prompt_tokens) && r.prompt_tokens > 0 && num(r.reused) ? (r.reused / r.prompt_tokens) * 100 : null
  return {
    key: "prefix",
    label: t("ov.kpi.prefixHit"),
    value: hit == null ? "-" : `${fmt(hit, 2)}%`,
    scope:
      r && num(r.prompt_tokens)
        ? `${fmt(r.prompt_tokens)} tok${num(r.prompt_ms) ? ` in ${(r.prompt_ms / 1000).toFixed(2)} s` : ""}`
        : "-",
    meter: hit == null ? undefined : { fraction: hit / 100, label: `${fmt(hit, 2)}%` },
  }
}

/* ---------- VRAM (vanilla drawVram) ---------- */

export function vramTile(m: Metrics): KpiTile {
  const G = (m.hardware?.gpus ?? []).filter((g) => num(g.mem_used) && num(g.mem_total))
  if (!G.length) return { key: "vram", label: t("ov.kpi.vram"), value: "-", scope: "" }
  const used = G.reduce((acc, g) => acc + (g.mem_used ?? 0), 0)
  const total = G.reduce((acc, g) => acc + (g.mem_total ?? 0), 0)
  const part = (k: string) => G.reduce((acc, g) => acc + (num(g.vram_parts?.[k]) ? (g.vram_parts?.[k] as number) : 0), 0)
  const ex = part("experts")
  const kv = part("kv")
  return {
    key: "vram",
    label: t("ov.kpi.vram"),
    value: `${gib(used)}/${gib(total)}`,
    unit: "GiB",
    scope: ex || kv ? [ex ? `experts ${gib(ex)}` : "", kv ? `KV ${gib(kv)}` : ""].filter(Boolean).join(" · ") + " GiB" : t("ov.kpi.vramGpus", { n: G.length, s: G.length > 1 ? "s" : "" }),
    title: G.map((g) => `GPU ${g.index}: ${gib(g.mem_used)} / ${gib(g.mem_total)} GiB`).join("\n"),
    meter: { fraction: total ? used / total : 0, label: `${gib(used)} of ${gib(total)} GiB` },
  }
}

/** The whole KPI row in display order. */
export function buildKpis(m: Metrics, slots: SlotRow[]): KpiTile[] {
  return [engineStateTile(m), decodeTile(m, slots), prefillTile(m), slotsTile(m), prefixTile(m), vramTile(m)]
}

/* ---------- identities (vanilla visionBadge / effortTip / identityCell) ---------- */

const EFFORT_NOTE: Record<string, string> = { max: "widest thinking", default: "template's own level", off: "thinking disabled" }
const VISION_NOTE: Record<string, StringKey> = { cpu: "ov.slots.visionNote.cpu", gpu: "ov.slots.visionNote.gpu", cache: "ov.slots.visionNote.cache" }

export function effortTip(v: string | null | undefined): string {
  return v == null
    ? t("ov.slots.effortNotReported")
    : t("ov.slots.effortTip", { v }) + (EFFORT_NOTE[v] ? ` · ${EFFORT_NOTE[v]}` : "")
}

export interface VisionBadge {
  route: string
  ms: number | null
  title: string
}

/** Image encoding route; vision_encode_ms is the encoder's own metric, not the request's wall time. */
export function visionBadge(r: { vision_route?: string | null; vision_encode_ms?: number | null }): VisionBadge | null {
  const route = r.vision_route == null ? "" : String(r.vision_route)
  const ms = num(r.vision_encode_ms) && r.vision_encode_ms >= 0 ? r.vision_encode_ms : null
  if (!route && ms == null) return null
  const tip = [
    route ? `Image ${VISION_NOTE[route] ? t(VISION_NOTE[route]) : `route ${route}`}` : "Image encoding reported",
    ms == null ? "" : t("ov.slots.encoderMs", { ms: fmt(ms, 1) }),
  ]
    .filter(Boolean)
    .join("; ")
  return { route: route || "image", ms, title: tip }
}
