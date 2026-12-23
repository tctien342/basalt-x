/** What is due now on a source's way, and what is said before it. No React. */
import { duration, int } from "@/lib/format"
import { count, isRows, type Overview, type SourceDetail } from "./domain"
import { toOwn } from "@/features/train/domain"
import { onFor, type Pack } from "./packData"


const ENDED = ["ready", "done", "stopped", "failed"]          // ready: taken out of the queue
export const underWay = (s: SourceDetail) => !!s.pack?.job && !ENDED.includes(s.pack.job.state)

/** Whether the text was written with other blocks behind the facts than there are now: a pack would not have what they make. */
export const otherBlocks = (s: SourceDetail) => !!s.learnt?.v && (s.learnt.blocks?.sha ?? "") !== (s.fact_script?.sha ?? "")

export type Step = "read" | "empty" | "write" | "writing" | "train" | "training" | "use" | "used" | "none" | "written"
/** The step of a source's way that is due, or going on. `pack`: the one that was made from it. */
export function stepOf(s: SourceDetail, pack?: Pack): Step {
  const l = s.learnt, last = pack?.versions?.at(-1)?.added_at, taught = pack?.origin?.version
  if (s.writing) return "writing"
  if (!s.version) return s.state === "idle" ? "empty" : "read"
  if (underWay(s)) return "training"
  if (!l?.v || l.v !== s.version || otherBlocks(s)) return "write"
  if (!l.facts && !pack) return "none"
  const newer = !!pack && (taught !== undefined && taught < l.v || typeof last === "number" && (l.at ?? 0) > last)
  if ((!pack || newer) && s.pack && !s.pack.why && l.facts) return "train"
  return !pack ? "written" : onFor(pack).length ? "used" : "use"
}
export const byAlias = (p: Pack): string => `on for ${onFor(p).join(", ")}`

/** How long the writing will take, as far as this server can tell from the texts that it wrote. */
export function writeTime(s: SourceDetail, o: Overview, most: number): string {
  if (s.learnt?.v && s.learnt.seconds) return `The last one took ${duration(s.learnt.seconds)}. What did not change is not written again.`
  const rates = o.sources.map((x) => x.learnt).filter((l) => l?.facts && l.seconds).map((l) => l!.seconds! / l!.facts!).sort((a, b) => a - b), facts = isRows(s) ? Math.min(most, s.pages) : most
  if (!rates.length) return "Not measured here yet. How far it is stands here while it goes on."
  return `At most about ${duration(rates[Math.floor(rates.length / 2)] * facts)}, going by the ${count(rates.length, "text")} written here before.`
}

/** Said before a pack is trained: how much, how long, and whether somebody is answered meanwhile. */
export function trainSays(s: SourceDetail): [string, string][] {
  const night = s.pack?.night, n = s.learnt?.facts ?? 0, seconds = s.pack?.seconds, weak = s.learnt?.weak
  return [
    ["Facts", `${weak === undefined ? "At most " : ""}${int(n)}, each found by its own name.${weak === undefined ? " This text was written before facts with weak names were left out; that happens now, when it is trained." : weak ? ` ${int(weak)} more are left out because a pack would not find them reliably: see "Weak name" under Facts.` : ""}`],
    ["Time", seconds != null ? `About ${duration(seconds)}, longer when chats interrupt it.` : "Not known yet: this way of training has not been measured here."],
    ["Meanwhile", s.pack?.beside ? "The engine goes on answering. It lends one of the two cards to the training, so answers are slower until it is done." : "The engine is off. A request wakes it, which took 23 to 93 seconds when measured: the training pauses, and goes on once the engine has been idle again."],
    ...(night ? [["Tonight", `Between ${toOwn(night.start, night.tz)} and ${toOwn(night.end, night.tz)} your time, before the adapters. What is not done by then goes on the next night.${night.enabled ? "" : " The night queue is off at the moment, so nothing starts until you turn it on."}`] as [string, string]] : []),
    ["After it", "The pack is in the library, switched off everywhere, and nothing has tested it. Switch it on for an alias and ask about some of the names."],
  ]
}
