/** What the Cache view of the Engine page says about each cache: the words, the groups, and the figures of a row. No React. */
import type { CacheRow, CachesResponse } from "@/api/types"
import { bytes, duration, int, percent, tokens } from "@/lib/format"

export type Place = CacheRow["place"]
export interface CacheText {
  label: string
  /** What it makes faster. */
  what: string
  /** What a reset takes away and what that costs, for the question before it. */
  lost: string
  /** Said once it is done; else how much was freed. */
  done?: string
}

export const GROUPS: readonly { title: string; note: string; keys: readonly string[] }[] = [
  { title: "Conversations", note: "What was read, kept so that the next message reads only what is new. The chats themselves are not touched.", keys: ["chats-gpu", "chats-ram", "chats-ssd", "prompt-starts"] },
  { title: "Experts", note: "Which parts of the model lie where they are fastest.", keys: ["expert-profile", "expert-copies", "experts-kept"] },
  { title: "Reading and tables", note: "Pictures, documents, sources and tables that were worked out once.", keys: ["ngram-rows", "pictures", "picture-files", "documents", "knowledge-vectors", "gpu-programs"] },
]

export const TEXT: Readonly<Record<string, CacheText>> = {
  "chats-gpu": { label: "Conversations on the cards", what: "The next message of a chat that waits in a slot starts at once.",
    lost: "The conversations of idle slots leave the graphics cards. Running requests keep theirs. The next message of such a chat takes its text from RAM or the SSD if it is there, else it is read again: a few seconds for a long one." },
  "chats-ram": { label: "Conversations in RAM", what: "A chat that left its slot comes back in a moment.",
    lost: "They are dropped and not written to the SSD on the way. The next message of such a chat takes what the SSD has, else its text is read again: a few seconds for a long one." },
  "chats-ssd": { label: "Conversations on the SSD", what: "Older chats, and all of them after a restart, go on without reading their text again.",
    lost: "They are deleted from the SSD. The next message of an older chat reads its whole text again: a few seconds, for a very long one up to a minute. Prompt starts stay." },
  "prompt-starts": { label: "Prompt starts of the aliases", what: "The fixed first part of every alias, its instructions, tools and notes, is ready before you write.",
    lost: "The first message to each alias waits until its start is read, a few seconds. The server reads them again by itself while nothing else runs." },
  "expert-profile": { label: "Learned expert list", what: "Which experts lie on the graphics cards, learned from what you asked and kept over restarts.",
    lost: "Everything learned is forgotten, also the saved file, and the cards take the experts of the list the model came with. Writing can be slower until the engine has learned your work again. It takes some seconds and waits for no request: while one runs it is refused.",
    done: "The learned expert list is back to the one the model came with" },
  "expert-copies": { label: "2-bit copies of experts", what: "Small copies in RAM stand in for experts that no card holds.",
    lost: "All copies go, and what is known about which are wanted. They come back from the SSD one by one as experts are missed, some minutes of writing. The RAM set aside for them stays. While a request runs it is refused." },
  "experts-kept": { label: "All experts in RAM", what: "The model's experts themselves; they stay in RAM between two starts, so a restart takes seconds." , lost: "" },
  "ngram-rows": { label: "Rows of the n-gram table", what: "Rows of the big table on the SSD that were used lately are read from RAM. A restart brings them back.",
    lost: "All rows leave RAM, also the saved list of them, and are read from the SSD again when they are needed. Reading and writing are a little slower for the next few thousand tokens." },
  "pictures": { label: "Pictures in the engine", what: "A picture sent again with every turn is not sent to the engine again.",
    lost: "The next message with one of these pictures sends it to the engine again, some milliseconds each." },
  "picture-files": { label: "Encoded pictures", what: "A picture the server has seen is not encoded again.",
    lost: "A picture that comes again is encoded again, about a second or more each on the processor. Pictures of running requests stay." },
  "documents": { label: "Documents read", what: "The text of a PDF that is sent with every turn is taken out once.",
    lost: "A PDF that comes again is read again, a few seconds for a long one." },
  "knowledge-vectors": { label: "Search vectors of the knowledge sources", what: "Passages are found by meaning, not only by their words.",
    lost: "All vectors are deleted and made again from the kept text while nobody asks, some minutes to an hour with many sources. Until then a search finds passages by their words alone. The sources stay as they are." },
  "gpu-programs": { label: "Compiled GPU programs", what: "The driver compiled the engine's programs for these cards once; a start takes them from here.",
    lost: "The next start compiles them again, some only when they are first used, so the first messages after it can be slower. Useful after a new driver, when old ones only take space." },
}

export const textOf = (key: string): CacheText => TEXT[key] ?? { label: key, what: "", lost: "It is emptied and fills again with use." }

/** The rows in the groups' order; what this page has no words for stands at the end, so that nothing is hidden. */
export function grouped(rows: readonly CacheRow[]): { title: string; note: string; rows: CacheRow[] }[] {
  const known = new Set(GROUPS.flatMap((g) => g.keys))
  const out = GROUPS.map((g) => ({ title: g.title, note: g.note, rows: g.keys.flatMap((k) => rows.filter((r) => r.key === k)) }))
  return [...out, { title: "Other", note: "", rows: rows.filter((r) => !known.has(r.key)) }].filter((g) => g.rows.length)
}

/** Why it cannot be emptied here, or what its state is, in words. */
export function noteOf(r: CacheRow): string {
  if (r.why) return r.why
  if (r.key === "expert-profile") return r.note === "shipped" ? "As the model came, nothing learned yet" : r.note === "learned" ? "Learned from use" : ""
  if (r.key === "experts-kept") return `${r.note === "goes" ? "Leaves" : "Stays in"} RAM when the engine stops, as Fast restart in the settings says`
  return ""
}

/** The figures of a row, each a short phrase. */
export function figures(r: CacheRow): string[] {
  const out: string[] = []
  if (r.entries !== undefined) {
    const of = r.most !== undefined && r.most > 0 ? ` of ${int(r.most)}` : ""
    out.push(r.key === "expert-profile" ? `${int(r.entries)}${of} experts on the cards` : r.key === "chats-gpu" ? `${int(r.entries)} idle in ${int(r.most)} slots` : `${int(r.entries)}${of} ${unit(r)}`)
  }
  if (r.hits !== undefined && r.asked) out.push(`${percent(r.hits, r.asked)} of ${tokens(r.asked)} lookups found here${r.filling_s === undefined ? "" : ` in ${duration(coarse(r.filling_s))}`}`)
  if (r.oldest_s !== undefined && r.entries !== 0) out.push(`oldest not used for ${duration(coarse(r.oldest_s))}`)
  return out
}
const UNITS: Record<string, [string, string]> = { "ngram-rows": ["row", "rows"], "expert-copies": ["copy", "copies"], "experts-kept": ["expert", "experts"], "knowledge-vectors": ["vector", "vectors"], "gpu-programs": ["file", "files"], pictures: ["picture", "pictures"], "picture-files": ["picture", "pictures"], documents: ["document", "documents"], "prompt-starts": ["start", "starts"] }
const unit = (r: CacheRow) => (UNITS[r.key] ?? ["conversation", "conversations"])[r.entries === 1 && !r.most ? 0 : 1]
/** Whole minutes from the second minute on: a figure read every few seconds should not count seconds. */
const coarse = (s: number) => (s < 60 ? Math.round(s) : Math.floor(s / 60) * 60)

export const sizeOf = (r: CacheRow): string => (r.room > 0 && r.room !== r.bytes ? `${bytes(r.bytes)} of ${bytes(r.room)}` : bytes(r.bytes))

export interface Lane { place: Place; label: string; total: number; caches: number; other: number; rows: CacheRow[] }
const LANES: readonly [Place, string][] = [["vram", "Graphics cards"], ["ram", "RAM"], ["ssd", "SSD"]]
/** One bar a place: its caches, the largest first, and what everything else there takes. */
export function lanes({ caches, places }: CachesResponse): Lane[] {
  return LANES.flatMap(([place, label]) => {
    const rows = caches.filter((r) => r.place === place && r.bytes > 0).sort((a, b) => b.bytes - a.bytes), sum = rows.reduce((n, r) => n + r.bytes, 0), at = places[place]
    if (!at && !rows.length) return []
    const total = Math.max(at?.total ?? 0, sum)
    return [{ place, label, total, caches: sum, other: Math.max(0, (at?.used ?? 0) - sum), rows }]
  })
}

/** Said above the page when the engine's own caches are not in the list. */
export const ENGINE_NOTE: Partial<Record<CachesResponse["engine"], string>> = {
  unloaded: "The model is not loaded, so only what the server keeps itself is shown.",
  asleep: "The model is asleep, so only what the server keeps itself is shown. Wake it to see the rest.",
  busy: "The engine did not answer in time. Its caches are shown again when it does.",
  unknown: "This engine cannot say what its caches hold. Only what the server keeps itself is shown.",
}
