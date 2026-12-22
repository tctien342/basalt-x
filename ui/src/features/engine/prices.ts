import type { MetricsTotals } from "@/api/types"
import { isNum, NONE } from "@/lib/format"

export const PRICES = [
  { key: "cost_input_per_million", label: "Prompt tokens" },
  { key: "cost_output_per_million", label: "Written tokens" },
  { key: "cost_cache_write_per_million", label: "Prompt tokens read and cached", hint: "Cache write price. Leave empty to use the input price.", optional: true },
  { key: "cost_cache_hit_per_million", label: "Prompt tokens from cache", hint: "Cache read price. Leave empty to use the input price.", optional: true },
] as const
export type PriceKey = (typeof PRICES)[number]["key"]

export const usd = (v: unknown): string => (isNum(v) ? `$${v.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: v < 1 ? 4 : 2 })}` : NONE)

/** The form's text from the totals. A cache price equal to the input price shows as empty, "same as input". */
export function priceDraft(t?: MetricsTotals): Record<PriceKey, string> {
  const input = t?.cost_input_per_million ?? 0
  return Object.fromEntries(PRICES.map((p) => {
    const v = t?.[p.key]
    return [p.key, !v && v !== 0 ? "" : "optional" in p ? (v === input ? "" : String(v)) : v ? String(v) : ""]
  })) as Record<PriceKey, string>
}

/** The body of POST /api/pricing, or null when a field is not a price. */
export function priceBody(draft: Record<PriceKey, string>): Record<PriceKey, number | null> | null {
  const body = {} as Record<PriceKey, number | null>
  for (const p of PRICES) {
    const text = draft[p.key].trim().replace(",", ".")
    const v = text ? Number(text) : "optional" in p ? null : 0
    if (v !== null && !(Number.isFinite(v) && v >= 0)) return null
    body[p.key] = v
  }
  return body
}
