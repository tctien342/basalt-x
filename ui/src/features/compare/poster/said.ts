// What the shared picture says of each alias and of all of them: only what differs stands at a card, what is the same is said once. No React, no canvas.
import type { Who } from "../Column"
import { int } from "@/lib/format"
import { apartBy, levelName, measuredOn, rateSaid, spread, verdictOf, writerOf, type Run, type Side, type Verdict } from "../domain"

/** An alias of a comparison with those of its answers that are in the picture, by their place in `sides`. */
export interface Picked { run: Run; who: globalThis.Pick<Who, "hidden">; /** Of its column, from the left. */ place: number; ats: number[] }
/** A figure at its fixed place in every card. `labels`: what it is, the longest way to say it first. `best`: a fact, no judgement. */
export interface Figure { big: string; labels: string[]; best: boolean }
/** An answer in figures: its bar, and one line where an alias has several. */
export interface Told { tokens: { all: number; thought: number; answer: number; more: number } | null; verdict: Verdict | null; line: string[] }
export interface Card { /** What it has and others have not. */ note: string; /** Why its figures are not to be held against the others: another prompt, a speed measured on something else. */ apart: string; figures: Figure[]; outs: Told[] }
/** `scale`: tokens of the longest answer, for all bars; 0 when there are none, and when they would compare what is not alike. */
export interface Said { /** The same for all of them. */ same: string[]; cards: Card[]; measured: string; scale: number }

type Column = Run["columns"][number]
/** What an alias was set to when it was asked, in words. */
function settings(c: Column, temperature: number | null): Record<string, string> {
  const d = c.was?.defaults ?? {}, effort = c.effort || (typeof d.reasoning_effort === "string" ? d.reasoning_effort : ""), heat = temperature ?? d.temperature, list = d.expert_mode, k = d.adaptive_k
  return {
    thinking: !effort ? "" : effort === "none" ? "no thinking" : `${effort === "xhigh" ? levelName(effort) : effort} thinking`,
    adapters: c.was?.adapters === undefined ? "" : c.was.adapters.length ? `with ${c.was.adapters.map((a) => (a.strength === 1 ? a.id : `${a.id} at ${a.strength}`)).join(" + ")}` : "no adapter",
    experts: list && list !== "full" ? `experts: ${String(list)}` : c.was?.defaults ? "all experts" : "",
    temperature: typeof heat === "number" ? `temperature ${heat}` : "",
    each: k ? `experts a word: ${String(k)}` : c.was?.defaults ? "ten experts a word" : "",
  }
}
const first = (t: string) => t.charAt(0).toUpperCase() + t.slice(1)
/** Not said: where another has an adapter or a list, one sees that this has none. */
const USUAL = new Set(["no adapter", "all experts", "ten experts a word"])

const tokensOf = ({ figures: f }: Side): Told["tokens"] => (f.tokens === undefined ? null : { all: f.tokens, thought: f.thought ?? 0, answer: f.answer ?? f.tokens - (f.thought ?? 0), more: f.more ?? 0 })
/** The place of the only lowest one; -1 when one is not known, or two are the same. */
function only(all: (number | undefined)[]): number {
  if (all.some((v) => v === undefined)) return -1
  const least = Math.min(...all as number[]), at = all.indexOf(least)
  return all.lastIndexOf(least) === at ? at : -1
}
/** All that was asked: answers to the same are alike. */
const askedOf = (r: Run) => JSON.stringify([r.prompt.trim(), r.note.trim(), r.files.map((f) => [f.name, f.size])])

/** `lead`: the comparison whose picture it is; the others are held against it, wherever they stand. */
export function saidOf(cards: Picked[], lead = cards[0].run): Said {
  const hidden = cards.map((c) => c.run.hidden || c.who.hidden), shy = hidden.some(Boolean), open = cards.filter((_, i) => !hidden[i]), sides = cards.map((c) => c.ats.map((at) => c.run.sides[at]))
  const strange = cards.map((c) => askedOf(c.run) !== askedOf(lead)), alike = !strange.some(Boolean), fair = cards.length > 1 && alike && !shy
  const outs = cards.map(({ run }, i) => sides[i].map((s): Told => {
    const t = hidden[i] ? null : tokensOf(s), rate = s.speed?.rate
    return { tokens: t, verdict: run.kind === "text" ? null : verdictOf(s), line: [run.way !== "measured" || hidden[i] ? "" : rate == null ? "no speed" : rateSaid(rate), t ? `${int(t.all)} tokens${s.cut ? ", cut" : ""}` : ""].filter(Boolean) }
  }))
  const wrote = apartBy(open.map((c) => writerOf(c.run, c.run.order[c.place])))
  const set = open.map((c, i): Record<string, string> => ({ writer: wrote[i] && `written by ${wrote[i]}`, ...settings(c.run.columns[c.run.order[c.place]], c.run.temperature) })), keys = Object.keys(set[0] ?? {}), same = cards.length > 1 && !shy ? keys.filter((k) => set.every((s) => s[k] === set[0][k])) : []
  const mean = sides.map((all, i) => { const known = all.map((s) => s.figures.tokens); return hidden[i] || known.some((v) => v === undefined) ? undefined : spread(known) })
  // an answer that ended too early, or is no good, is no fair one to have the fewest
  const least = fair ? only(mean.map((m) => m?.mean)) : -1, fewest = least >= 0 && sides[least].every((s) => s.state === "done" && !s.cut && !s.faulty) ? least : -1
  const speedOf = (c: Picked) => (c.run.way === "measured" ? c.run.speeds[c.run.order[c.place]] ?? null : undefined), speeds = cards.map((c, i) => (hidden[i] ? undefined : speedOf(c))), timed = speeds.some((v) => v !== undefined)
  // speeds are alike only on the same cards, pack and release
  const on = (c: Picked) => (c.run.measured ? measuredOn(c.run.measured) : ""), timers = open.filter((c) => c.run.way === "measured"), by = timers.find((c) => c.run === lead) ?? timers[0], other = cards.map((c, i) => !!by && speeds[i] !== undefined && on(c) !== on(by))
  const fastest = fair && timed && !wrote.some(Boolean) && !other.some(Boolean) && !cards.some((c) => c.run.measured?.mixed) ? only(speeds.map((v) => (v?.median == null ? undefined : -v.median))) : -1
  const counted = open.some((c) => c.run.sides.some((s) => s.figures.tokens !== undefined))
  return {
    cards: cards.map((c, i): Card => {
      const all = sides[i], figures: Figure[] = [], v = speeds[i], m = mean[i], t = outs[i][0]?.tokens, cut = all.some((s) => s.cut) ? ", cut at its limit" : "", mine = set[open.indexOf(c)]
      const apart = [strange[i] ? (c.run.prompt.trim() === lead.prompt.trim() ? "other instruction or files" : `other prompt: “${c.run.prompt.trim().replace(/\s+/g, " ").slice(0, 120)}”`) : "", other[i] ? `speed measured on ${c.run.measured && c.run.measured.pack !== by!.run.measured?.pack ? c.run.measured.pack : on(c) || "something else"}` : ""].filter(Boolean)
      // where there are two things to say the long one comes last, as it may be cut
      const told = { apart: first(apart.reverse().join(", ")), outs: outs[i] }
      if (hidden[i]) return { note: "", figures, ...told }
      if (timed) figures.push(v?.median == null ? { big: "–", labels: [v === undefined ? "speed not measured" : "no speed", "no speed"], best: false } : {
        big: v.median.toFixed(1), best: i === fastest,
        labels: [...(c.run.times > 1 && v.low !== v.high ? [`t/s, median of ${v.of}, ${v.low?.toFixed(1)} to ${v.high?.toFixed(1)}`] : []), c.run.times > 1 ? "t/s, median" : "", "t/s"].filter(Boolean).map((l) => (i === fastest ? l.replace("t/s", "t/s, highest") : l)),
      })
      if (m) {
        const what = i === fewest ? "fewest tokens" : "tokens"
        figures.push({ big: int(m.mean), best: i === fewest, labels: all.length > 1
          ? [...(m.low === m.high ? [] : [`${what} on average, ${int(m.low)} to ${int(m.high)}`]), `${what} on average`, what]
          : [`${what}${cut}: ${t ? [`${int(t.thought)} thinking`, `${int(t.answer)} answer`, ...(t.more ? [`${int(t.more)} retries`] : [])].join(", ") : ""}`, `${what}${cut}`, `${what}${cut && ", cut"}`] })
      } else if (counted) figures.push({ big: "–", labels: ["tokens not known", "tokens"], best: false })
      return { note: first([...keys.filter((k) => !same.includes(k)).map((k) => mine[k]).filter((t) => !USUAL.has(t)), all.length < c.run.times ? `${all.length} of ${c.run.times} answers` : ""].filter(Boolean).join(", ")), figures, ...told }
    }),
    same: same.map((k) => set[0][k]).filter((t) => t && !USUAL.has(t)),
    measured: by ? `Speed measured alone at the engine${by.run.measured ? `, on ${on(by)}${by.run.measured.mixed ? "; this changed in between" : ""}` : ""}` : "",
    scale: alike && !shy ? Math.max(0, ...outs.flat().map((o) => o.tokens?.all ?? 0)) : 0,
  }
}
