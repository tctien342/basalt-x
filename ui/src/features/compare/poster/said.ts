// What the shared picture says of each alias and of all of them: only what differs stands at a card, what is the same is said once. No React, no canvas.
import type { Who } from "../Column"
import { int } from "@/lib/format"
import { levelName, measuredOn, rateSaid, spread, verdictOf, type Run, type Side, type Verdict } from "../domain"

/** A figure at its fixed place in every card. `labels`: what it is, the longest way to say it first. `best`: a fact, no judgement. */
export interface Figure { big: string; labels: string[]; best: boolean }
/** An answer in figures: its bar, and one line where an alias has several. */
export interface Told { tokens: { all: number; thought: number; answer: number; more: number } | null; verdict: Verdict | null; line: string[] }
export interface Card { /** What it has and others have not. */ note: string; figures: Figure[]; outs: Told[] }
export interface Said { /** The same for all of them. */ same: string[]; cards: Card[]; measured: string }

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

/** `wants`: of each column, the answers that are shown, by their place in `sides`. */
export function saidOf(run: Run, whos: Pick<Who, "hidden">[], wants: number[][]): Said {
  const hidden = run.hidden || whos.some((w) => w.hidden), sides = wants.map((ats) => ats.map((at) => run.sides[at])), several = run.times > 1
  const outs = sides.map((all) => all.map((s): Told => {
    const t = hidden ? null : tokensOf(s), rate = hidden ? null : s.speed?.rate
    return { tokens: t, verdict: run.kind === "text" ? null : verdictOf(s), line: [run.way !== "measured" || hidden ? "" : rate == null ? "no speed" : rateSaid(rate), t ? `${int(t.all)} tokens${s.cut ? ", cut" : ""}` : ""].filter(Boolean) }
  }))
  if (hidden) return { same: [], cards: outs.map((o) => ({ note: "", figures: [], outs: o })), measured: "" }

  const set = run.order.map((at) => settings(run.columns[at], run.temperature)), keys = Object.keys(set[0] ?? {}), same = keys.filter((k) => set.every((s) => s[k] === set[0][k]))
  const mean = sides.map((all) => { const known = all.map((s) => s.figures.tokens); return known.some((v) => v === undefined) ? undefined : spread(known) })
  // an answer that ended too early, or is no good, is no fair one to have the fewest
  const least = only(mean.map((m) => m?.mean)), fewest = least >= 0 && sides[least].every((s) => s.state === "done" && !s.cut && !s.faulty) ? least : -1
  const speeds = run.way === "measured" ? run.order.map((at) => run.speeds[at]) : null, fastest = speeds && !run.measured?.mixed ? only(speeds.map((v) => (v?.median == null ? undefined : -v.median))) : -1
  const cards = sides.map((all, i): Card => {
    const figures: Figure[] = [], v = speeds?.[i], m = mean[i], t = outs[i][0]?.tokens, cut = all.some((s) => s.cut) ? ", cut at its limit" : ""
    if (speeds) figures.push(v?.median == null ? { big: "–", labels: ["no speed"], best: false } : {
      big: v.median.toFixed(1), best: i === fastest,
      labels: [...(several && v.low !== v.high ? [`t/s, median of ${v.of}, ${v.low?.toFixed(1)} to ${v.high?.toFixed(1)}`] : []), several ? "t/s, median" : "", "t/s"].filter(Boolean).map((l) => (i === fastest ? l.replace("t/s", "t/s, highest") : l)),
    })
    if (m) {
      const what = i === fewest ? "fewest tokens" : "tokens"
      figures.push({ big: int(m.mean), best: i === fewest, labels: all.length > 1
        ? [...(m.low === m.high ? [] : [`${what} on average, ${int(m.low)} to ${int(m.high)}`]), `${what} on average`, what]
        : [`${what}${cut}: ${t ? [`${int(t.thought)} thinking`, `${int(t.answer)} answer`, ...(t.more ? [`${int(t.more)} retries`] : [])].join(", ") : ""}`, `${what}${cut}`, `${what}${cut && ", cut"}`] })
    } else if (run.sides.some((s) => s.figures.tokens !== undefined)) figures.push({ big: "–", labels: ["tokens not known", "tokens"], best: false })
    return { note: first([...keys.filter((k) => !same.includes(k)).map((k) => set[i][k]).filter((t) => !USUAL.has(t)), all.length < run.times ? `${all.length} of ${run.times} answers` : ""].filter(Boolean).join(", ")), figures, outs: outs[i] }
  })
  return {
    cards, same: same.map((k) => set[0]?.[k]).filter((t) => t && !USUAL.has(t)),
    measured: speeds ? `Speed measured alone at the engine${run.measured ? `, on ${measuredOn(run.measured)}${run.measured.mixed ? "; this changed in between" : ""}` : ""}` : "",
  }
}
