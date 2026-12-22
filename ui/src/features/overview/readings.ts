/** What the Overview shows, worked out from one engine frame. No React here. */
import type { MetricsRequest } from "@/api/types"
import type { Frame } from "@/app/engine"
import { duration, fixed, int, isNum, percent, tokens } from "@/lib/format"

export interface Reading { label: string; value: string; unit?: string; note: string; dim?: boolean; tone?: string }

const fresh = (r: MetricsRequest): number | null => (isNum(r.prompt_tokens) && isNum(r.reused) ? Math.max(0, r.prompt_tokens - r.reused) : null)
/** A read this short says nothing about the reading speed. */
const MIN_READ = 512

export function readings(f: Frame): Reading[] {
  const l = f.live, generating = l.state === "generating", reading = l.state === "reading" || (f.slots ?? []).some((s) => s.state === "prefill")
  const lastDecode = f.requests.find((r) => isNum(r.decode_tok_s)), lastRead = f.requests.find((r) => (fresh(r) ?? 0) >= MIN_READ && isNum(r.prompt_ms) && r.prompt_ms > 0)
  const active = l.slots?.active ?? 0, total = l.slots?.total ?? 0, queued = l.queued ?? 0
  const t = f.totals
  return [
    {
      label: "Generating", tone: "text-ember", unit: "tok/s", value: fixed(generating ? l.tok_s : lastDecode?.decode_tok_s), dim: !generating,
      note: generating ? `Now, over ${active} ${active === 1 ? "slot" : "slots"}` : lastDecode ? "Last request" : "No request yet",
    },
    {
      label: "Reading prompts", tone: "text-read", unit: "tok/s", dim: !reading,
      value: int(reading ? l.prefill_tok_s_mean : lastRead ? fresh(lastRead)! / ((lastRead.prompt_ms as number) / 1000) : null),
      note: reading ? "Now, average of this read" : lastRead ? `Last read: ${tokens(fresh(lastRead))} new tokens in ${duration((lastRead.prompt_ms as number) / 1000)}` : "No read yet",
    },
    {
      label: "Prompt from cache", value: percent(t?.reused, t?.prompt, 1).replace("%", ""), unit: "%",
      note: t ? `${tokens(t.reused)} of ${tokens(t.prompt)} tokens, all requests` : "No request yet",
    },
    { label: "Slots in use", value: String(active), unit: `of ${total}`, dim: active === 0, note: queued ? `${queued} waiting` : "Nobody is waiting" },
  ]
}

export interface Room { card0: number; card1: number; total: number }

/** How many experts each card has room for, and how many there are. (The map's own marks are not a count: see `places`.) */
export function room({ engine: e }: Frame): Room | null {
  if (!isNum(e.expert_slots) || !isNum(e.expert_total) || !e.expert_total) return null
  const card0 = isNum(e.expert_slots_primary) ? Math.min(e.expert_slots_primary, e.expert_slots) : e.expert_slots
  return { card0, card1: e.expert_slots - card0, total: e.expert_total }
}

/** The last 60 readings, padded so that the newest is at the right. */
export function last60(values: readonly (number | null)[] | undefined): (number | null)[] {
  const v = (values ?? []).slice(-60)
  return [...Array<null>(60 - v.length).fill(null), ...v]
}

/** Reading of all slots: their sum, and the engine's own mean for the time before this page was open. */
export function readAll(mean: readonly (number | null)[] | undefined, slots: readonly (number | null)[][]): (number | null)[] {
  return last60(mean).map((v, i) => (slots[0]?.[i] == null ? v : slots.reduce((sum, s) => sum + (s[i] ?? 0), 0)))
}

export const requestRead = fresh
