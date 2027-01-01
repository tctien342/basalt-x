/** What the shared report of the benchmark says: one or several runs, the machine, what made it fast, and what to mind. Drawn by picture.ts. No React. */
import { aliasName, fixed, int, isNum } from "@/lib/format"
import { ADDRESS } from "@/lib/mark"
import { atOnce, FIXTURES, ORDER, type Fixture, type Result, type Row } from "./bench"

export const MOST = 8
export const WRITING = ["conv", "prose", "struct"] as const satisfies readonly Fixture[]

/** The speed over the three writing prompts as if each had as many tokens: their harmonic mean. The plain mean would let the fast one count for more than the time it saves. */
export const writing = (r: Result): number => WRITING.length / WRITING.reduce((s, id) => s + 1 / Math.max(r.rows[id].tps, 0.01), 0)

export interface Entry {
  run: Result; name: string
  /** What tells it from the others: settings, and the pack, release, day or machine when these differ. */
  differs: string[]
  writing: number; reading: number
  /** Against the reference, per cent; null for the reference itself and when there is only one run. */
  faster: { writing: number; reading: number } | null
  /** What a reader of its figures has to know. */
  mind: string[]
}
export interface Report { entries: Entry[]; /** Whose figures the percentages go by. */ against: string; /** The model in use, as the runs name it. */ base: string; machine: string; model: string; /** What was on for all of them. */ on: string[]; measured: string[]; mind: string[]; release: string; day: string }

/** What an alias has that is no acceleration, among the texts of `setupOf`. "Looped" says nothing here: the prompts run without thinking, so no reply loops. */
const OTHER = /^(Adapters? |Quality mode$|Prompts read with all experts$)/, SILENT = /^(Looped(, \d passes)?$|Short prompts in Performance$)/
const day = (at: number) => new Date(at * 1000).toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric" })
const packOf = (r: Result) => (r.pack ?? "").replace(/\.[a-z0-9]+$/i, "")
const machineOf = (r: Result) => [r.gpu.replace(/, [\d +]+ GB( each)?$/, ""), r.cpu].join(" ")
const span = (v: number[], digits: number) => { const [a, b] = [Math.min(...v), Math.max(...v)].map((n) => fixed(n, digits)); return a === b ? a : `${a} to ${b}` }
/** Settings side by side; one of them may have a comma in it. */
export const listed = (v: string[]): string => v.map((t, i) => (i ? low(t) : t)).join("; ")
const join = (v: string[]) => (v.length > 1 ? `${v.slice(0, -1).join(", ")} and ${v.at(-1)}` : v[0] ?? "")
/** Not the name of a pack. */
const low = (t: string) => (/^[A-Z][a-z]+( |,|$)/.test(t) ? t[0].toLowerCase() + t.slice(1) : t)

/** "63 % of drafts kept, 2.5 tokens a step", of one prompt. */
export const drafted = (r: Row): string => (isNum(r.acc) && isNum(r.len) ? `${fixed(r.acc, 0)} % of drafts kept, ${fixed(r.len, 1)} tokens a step` : "")

/** `runs`: one to eight; `base`: the model in use, by whose name the aliases are shortened. The fastest writer comes first. */
export function reportOf(runs: readonly Result[], base?: string | null): Report {
  const some = <T,>(of: (r: Result) => T) => new Set(runs.map(of)).size > 1, one = runs.length === 1, known = runs.filter((r) => r.speedups)
  const settings = (r: Result) => [...r.setup.filter((t) => !SILENT.test(t)), ...(r.speedups ?? [])]
  // what every run that says it has; a run from before 2026-12-31 does not say all of it
  const all = settings(runs[0]).concat(known[0]?.speedups ?? []).filter((t, i, v) => v.indexOf(t) === i && (known[0]?.speedups?.includes(t) ? known : runs).every((r) => settings(r).includes(t)))
  const differ = { pack: some(packOf), build: some((r) => r.build), parallel: some(atOnce), machine: some(machineOf) }
  const twice = (r: Result) => runs.filter((x) => x.model === r.model).length > 1
  const own = runs.filter((r) => r.model === (r.base ?? base)), against = own.length === 1 ? own[0] : [...runs].sort((a, b) => a.at - b.at)[0], per = (now: number, then: number) => (now / then - 1) * 100
  const entries = runs.map((r): Entry => ({
    run: r, name: aliasName(r.model, base), writing: writing(r), reading: r.rows.prefill.tps,
    differs: [
      !one && r.model === (r.base ?? base) ? "The model itself" : "",
      ...settings(r).filter((t) => (one ? OTHER.test(t) && t !== "Quality mode" : !all.includes(t))),
      differ.parallel ? `${atOnce(r)} at once` : "", differ.pack ? packOf(r) || "pack not known" : "", differ.build && r.build ? r.build : "", differ.machine ? machineOf(r) : "", twice(r) ? day(r.at) : "",
    ].filter(Boolean),
    faster: one || r === against ? null : { writing: per(writing(r), writing(against)), reading: per(r.rows.prefill.tps, against.rows.prefill.tps) },
    mind: [r.shared ? "Other work was running" : "", ORDER.some((id) => r.rows[id].est) ? "Estimated" : ""].filter(Boolean),
  })).sort((a, b) => b.writing - a.writing)

  const rows = runs.flatMap((r) => WRITING.map((id) => r.rows[id])).filter((r) => isNum(r.acc) && isNum(r.len)), kept = rows.length ? `${span(rows.map((r) => r.acc!), 0)} % of drafts kept, ${span(rows.map((r) => r.len!), 1)} tokens a step` : ""
  const speed = all.filter((t) => !OTHER.test(t)), drafting = speed.find((t) => t.includes("drafting,"))
  const on = [...(kept ? [`${drafting ?? "Drafting"} (${kept})`] : drafting ? [drafting] : []), ...speed.filter((t) => t !== drafting)]
  const newest = runs.reduce((a, b) => (b.at > a.at ? b : a)), sized = runs.find((r) => r.size && r.pack === newest.pack), of = (e: Entry[]) => join(e.map((x) => x.name))
  const shared = entries.filter((e) => e.run.shared), guessed = entries.filter((e) => ORDER.some((id) => e.run.rows[id].est)), uneven = [differ.parallel ? "requests at once" : "", differ.pack ? "model packs" : "", differ.build ? "releases" : "", differ.machine ? "machines" : ""].filter(Boolean)
  const same = all.filter((t) => OTHER.test(t) && t !== "Quality mode"), count = atOnce(newest)
  return {
    entries, base: newest.base ?? base ?? "", against: one ? "" : entries.find((e) => e.run === against)!.name,
    machine: differ.machine ? "" : [runs.map((r) => r.gpu).sort((a, b) => b.length - a.length)[0], newest.cpu].filter(Boolean).join("; "),
    model: differ.pack ? newest.base ?? base ?? "" : [packOf(newest) || newest.base || base, sized?.size ? `${int(sized.size / 1e9)} GB` : ""].filter(Boolean).join(", "),
    on,
    measured: [
      "Four fixed prompts, thinking off", !differ.parallel && count > 1 ? `the speed of all ${count} requests together` : "",
      "writing is the mean of the three texts, as if each had as many tokens", !one && same.length ? `all with ${same.map(low).join(", ")}` : "",
    ].filter(Boolean),
    mind: [
      shared.length ? `Other work was running${one ? "" : ` during ${of(shared)}`}, so ${shared.length > 1 || one ? "these figures are" : "its figures are"} too low.` : "",
      guessed.length ? `${one ? "Some figures" : `Some figures of ${of(guessed)}`} are estimated from the clock.` : "",
      uneven.length ? `Not measured alike: different ${join(uneven)}.` : "",
      runs.length > known.length && !one ? "Of older runs not every setting is known." : "",
    ].filter(Boolean),
    release: differ.build ? "" : newest.build, day: some((r) => day(r.at)) ? `${day(Math.min(...runs.map((r) => r.at)))} to ${day(newest.at)}` : day(newest.at),
  }
}

export const signed = (v: number): string => `${Math.round(v) ? (v < 0 ? "−" : "+") : ""}${fixed(Math.abs(v), 0)} %`
/** "4 requests at once", when it is the same for all. */
export const atOnceOf = (r: Report): string => { const all = new Set(r.entries.map((e) => atOnce(e.run))), [n] = all; return all.size > 1 ? "" : `${n} ${n > 1 ? "requests" : "request"} at once` }
/** The same facts as the picture, as Markdown. */
export function markdown(r: Report): string {
  const cell = (t: string) => t.replace(/\|/g, "\\|"), one = r.entries.length === 1, line = (c: string[]) => `| ${c.map(cell).join(" | ")} |`
  const figure = (row: Row, digits: number) => `${row.est ? "≈ " : ""}${fixed(row.tps, digits)}`
  const head = ["Alias", "Writing", ...WRITING.map((id) => FIXTURES[id].label), "Prompt reading", ...(one ? [] : [`Against ${r.against}`]), "Drafts", ...(r.entries.some((e) => e.differs.length) ? ["Its settings"] : []), ...(r.entries.some((e) => e.mind.length) ? ["Mind"] : [])]
  const rows = r.entries.map((e) => {
    const all = WRITING.map((id) => e.run.rows[id]).filter((x) => isNum(x.acc) && isNum(x.len))
    return [e.name, fixed(e.writing, 1), ...WRITING.map((id) => figure(e.run.rows[id], 1)), figure(e.run.rows.prefill, 0), ...(one ? [] : [e.faster ? `writing ${signed(e.faster.writing)}, reading ${signed(e.faster.reading)}` : "–"]),
      all.length ? `${span(all.map((x) => x.acc!), 0)} % kept, ${span(all.map((x) => x.len!), 1)} tokens a step` : "–", ...(head.includes("Its settings") ? [listed(e.differs) || "–"] : []), ...(head.includes("Mind") ? [e.mind.join(", ") || "–"] : [])]
  })
  const facts = [["Machine", r.machine], ["Model", r.model], ["On", listed(r.on)], ["Measured", [...r.measured, atOnceOf(r), r.day, r.release].filter(Boolean).join("; ")], ["Mind", r.mind.join(" ")]].filter(([, t]) => t)
  return ["**Basalt-X benchmark**, tokens a second", "", line(head), line(head.map(() => "---")), ...rows.map(line), "", ...facts.map(([k, t]) => `- ${k}: ${t}`), "", ADDRESS, ""].join("\n")
}
