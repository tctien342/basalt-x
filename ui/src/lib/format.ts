/** Numbers and times as the interface shows them. A missing value is always "–". */
export const NONE = "–"
export const isNum = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v)

// made once: `toLocaleString` with options makes a new one at each call, which was a third of the work of a long list
const WHOLE = new Intl.NumberFormat("en-US"), FIXED = Array.from({ length: 5 }, (_, d) => new Intl.NumberFormat("en-US", { minimumFractionDigits: d, maximumFractionDigits: d }))
const TIME = new Intl.DateTimeFormat([], { hour: "numeric", minute: "numeric", second: "numeric", hour12: false })

export const int = (v: unknown): string => (isNum(v) ? WHOLE.format(Math.round(v)) : NONE)
export const fixed = (v: unknown, digits = 1): string => (isNum(v) ? FIXED[digits].format(v) : NONE)
export const percent = (part: unknown, whole: unknown = 1, digits = 0): string => (isNum(part) && isNum(whole) && whole > 0 ? `${((part / whole) * 100).toFixed(digits)}%` : NONE)

/** Tokens: 940, 8.2K, 262K, 2.1M. */
export function tokens(v: unknown): string {
  if (!isNum(v)) return NONE
  if (v < 1000) return String(Math.round(v))
  if (v < 99_950) return `${+(v / 1000).toFixed(1)}K`
  if (v < 999_500) return `${Math.round(v / 1000)}K`
  if (v < 999_500_000) return `${+(v / 1e6).toFixed(1)}M`
  return `${+(v / 1e9).toFixed(1)}B`
}

const GIB = 1024 ** 3
export const gib = (bytes: unknown, digits = 1): string => (isNum(bytes) ? (bytes / GIB).toFixed(digits) : NONE)
export function bytes(v: unknown): string {
  if (!isNum(v)) return NONE
  if (v >= GIB) return `${(v / GIB).toFixed(1)} GiB`
  if (v >= 1024 ** 2) return `${Math.round(v / 1024 ** 2)} MiB`
  return `${Math.round(v / 1024)} KiB`
}

/** A length of time: 0.42 s, 12.4 s, 3 min 5 s, 2 h 10 min. */
export function duration(seconds: unknown): string {
  if (!isNum(seconds) || seconds < 0) return NONE
  if (seconds < 1) return `${seconds.toFixed(2)} s`
  if (seconds < 60) return `${seconds.toFixed(1)} s`
  const s = Math.round(seconds)
  if (s < 3600) return s % 60 ? `${Math.floor(s / 60)} min ${s % 60} s` : `${s / 60} min`
  if (s < 86_400) return `${Math.floor(s / 3600)} h ${Math.floor((s % 3600) / 60)} min`
  return `${Math.floor(s / 86_400)} d ${Math.floor((s % 86_400) / 3600)} h`
}

/** How long ago an epoch time in seconds was. */
export function ago(epoch: unknown, now = Date.now() / 1000): string {
  if (!isNum(epoch)) return NONE
  const s = Math.max(0, now - epoch)
  if (s < 5) return "just now"
  if (s < 60) return `${Math.floor(s)} s ago`
  if (s < 3600) return `${Math.floor(s / 60)} min ago`
  if (s < 86_400) return `${Math.floor(s / 3600)} h ago`
  if (s < 86_400 * 30) return `${Math.floor(s / 86_400)} d ago`
  return new Date(epoch * 1000).toLocaleDateString()
}
export const clock = (epoch: unknown): string => (isNum(epoch) ? TIME.format(epoch * 1000) : NONE)

/** What a family's alias names repeat: "qwen4-35b-" under the base "qwen4-35b-base", "qwen3.8-flash-next-" under a base without "-base". */
export function familyStem(base: string | null | undefined): string {
  if (base?.endsWith("-base")) return base.slice(0, -4)
  return base?.includes("-") ? `${base}-` : ""
}

/** "qwen4-35b-opencode-uncen" beside base "qwen4-35b-base" is "opencode-uncen". */
export function aliasName(model: string | null | undefined, base: string | null | undefined): string {
  if (!model) return NONE
  const stem = familyStem(base)
  return stem && model.startsWith(stem) ? model.slice(stem.length) : model
}
