// The settings the engine changes while it runs (/v1/engine/settings): what the Engine page and the chat tools share.
import type { EngineSetting, SettingValue } from "@/api/types"
import { isNum } from "./format"

/** Units as people read them: from this much on, 32768 MiB is 32 GiB and 600 s is 10 min. */
const LARGER: Record<string, { unit: string; per: number }> = { MiB: { unit: "GiB", per: 1024 }, s: { unit: "min", per: 60 } }
// made once: the Settings view writes all its values at every reading, and `toLocaleString` with options makes a new one at each call
const EXACT = new Intl.NumberFormat("en-US", { maximumFractionDigits: 6 }), ROUND = new Intl.NumberFormat("en-US", { maximumFractionDigits: 2 })

/** The setting in the unit a person sets it in; `per` of the server's unit make one of it. */
export function inLargerUnit(s: EngineSetting): EngineSetting & { per: number } {
  const larger = LARGER[s.unit ?? ""], per = larger && isNum(s.max) && s.max >= 10 * larger.per ? larger.per : 1
  if (per === 1) return { ...s, per }
  const of = <T,>(v: T) => (isNum(v) ? v / per : v)
  return { ...s, per, type: "float", unit: larger.unit, value: of(s.value), default: of(s.default), min: of(s.min), max: of(s.max), step: of(s.step) }
}

/** A value with its unit, as a person reads it. */
export function shown(s: EngineSetting, v: SettingValue): string {
  if (s.type === "bool" || typeof v === "boolean") return v ? "On" : "Off"
  const larger = isNum(v) && v >= (LARGER[s.unit ?? ""]?.per ?? Infinity) ? LARGER[s.unit!] : null
  const unit = larger?.unit ?? (v === 1 && s.unit && s.unit.length > 1 ? s.unit.replace(/s$/, "") : s.unit)
  const text = isNum(v) ? (larger ? ROUND : EXACT).format(v / (larger?.per ?? 1)) : v
  return unit === "%" ? `${text}%` : unit ? `${text} ${unit}` : String(text)
}

function wanted(s: EngineSetting): string {
  const kind = s.type === "int" ? "a whole number" : "a number"
  if (isNum(s.min) && isNum(s.max)) return `${kind} from ${s.min} to ${s.max}`
  return isNum(s.min) ? `${kind}, ${s.min} or more` : isNum(s.max) ? `${kind}, ${s.max} or less` : kind
}

/** What was typed or asked for as the setting's value, or what it has to be. The server checks again. */
export function check(s: EngineSetting, raw: unknown): { value: SettingValue } | { error: string } {
  if (s.type === "bool") return typeof raw === "boolean" ? { value: raw } : { error: "true or false" }
  if (s.type === "choice") {
    const hit = s.choices?.find((c) => String(c) === String(raw))
    return hit === undefined ? { error: `one of ${s.choices?.join(", ")}` } : { value: hit }
  }
  const n = typeof raw === "number" ? raw : typeof raw === "string" && raw.trim() ? Number(raw) : NaN
  const fits = Number.isFinite(n) && (s.type !== "int" || Number.isInteger(n)) && !(isNum(s.min) && n < s.min) && !(isNum(s.max) && n > s.max)
  return fits ? { value: n } : { error: wanted(s) }
}

/** One value to be sent; `null` is "back to the default". */
export interface Edit { setting: EngineSetting; value: SettingValue | null; error?: string }

/** The drafted values that differ from what runs now. */
export function edits(settings: EngineSetting[], draft: Record<string, unknown>): Edit[] {
  return settings.flatMap((s): Edit[] => {
    const raw = draft[s.key]
    if (!s.hot || raw === undefined) return []
    if (raw === null) return s.changed || s.value !== s.default ? [{ setting: s, value: null }] : []
    const r = check(s, raw)
    if ("error" in r) return [{ setting: s, value: null, error: r.error }]
    return r.value === s.value ? [] : [{ setting: s, value: r.value }]
  })
}

/** "3 → 2", "0.75 → default (0.5)". */
export const change = ({ setting: s, value }: Edit): string => `${shown(s, s.value)} → ${value === null ? `default (${shown(s, s.default)})` : shown(s, value)}`

/** What to send to put these keys back as they are now. */
export const before = (settings: EngineSetting[], keys: string[]): Record<string, SettingValue | null> =>
  Object.fromEntries(settings.filter((s) => keys.includes(s.key)).map((s) => [s.key, s.changed ? s.value : null]))
