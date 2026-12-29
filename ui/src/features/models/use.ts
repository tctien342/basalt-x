/** Which alias is at work now and how often the last requests asked for it. No React. */
import type { MetricsRequest, SlotRow } from "@/api/types"
import { clientRequests } from "@/lib/requests"

const NO_SLOTS: Use["slots"] = []

export interface Use {
  /** The slots that answer for it now, by their place (0 = slot 1). */
  slots: { at: number; reading: boolean; rate: number | null }[]
  /** How many of the `of` requests the server still knows were for it, and when the last one ended. */
  asked: number; of: number; last: number | null
}

export function usageOf(name: string, slots: readonly SlotRow[] | undefined, requests: readonly MetricsRequest[] | undefined): Use {
  const all = clientRequests(requests), mine = all.filter((r) => r.model === name)
  const busy = (slots ?? []).flatMap((s, at) => (s.is_processing && s.model === name ? [{ at, reading: s.state === "prefill", rate: s.state === "prefill" ? null : s.tok_s ?? null }] : []))
  return {
    slots: busy.length ? busy : NO_SLOTS,          // one list for all that rest, so their plates are not drawn again with each reading
    asked: mine.length, of: all.length, last: mine.reduce<number | null>((t, r) => Math.max(t ?? 0, r.time ?? 0) || null, null),
  }
}

export interface Layer { key: string; kind: "base" | "adapter" | "text" | "skills"; /** 0..1, how thick an adapter lies: its strength of at most 4, a strength of 1 at a half. */ weight: number; count: number }

/** What an alias is made of, from the bottom up: the model, its adapters in their order, its instructions, its skills. */
export function layersOf(a: { adapters: string[]; instructions: string; skills: readonly unknown[] }, strength: (id: string) => number): Layer[] {
  return [
    { key: "base", kind: "base", weight: 1, count: 1 },
    ...a.adapters.map((id): Layer => ({ key: id, kind: "adapter", weight: Math.sqrt(Math.min(4, Math.max(0, strength(id))) / 4), count: 1 })),
    ...(a.instructions ? [{ key: "+text", kind: "text", weight: 0, count: 1 } as const] : []),
    ...(a.skills.length ? [{ key: "+skills", kind: "skills", weight: 0, count: a.skills.length } as const] : []),
  ]
}
