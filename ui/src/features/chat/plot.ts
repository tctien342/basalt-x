// A chart in a reply: one JSON object, in the shape of a Chart.js config, which models write by heart, or a shorter one. Only its data is read; nothing in it runs.
import { isObj } from "./tools"

export type PlotKind = "bar" | "line" | "area" | "pie" | "scatter"
export interface PlotSeries { name: string; values: (number | null)[] }
export interface PlotPoint { x: number; y: number; name: string }
export interface Plot {
  kind: PlotKind; title: string; labels: string[]; series: PlotSeries[]
  /** Of a scatter, by series. */
  points: PlotPoint[][]
  horizontal: boolean; stacked: boolean; xTitle: string; yTitle: string
}
type Any = Record<string, unknown>

const KINDS: Record<string, PlotKind> = { bar: "bar", column: "bar", horizontalbar: "bar", line: "line", area: "area", pie: "pie", doughnut: "pie", donut: "pie", polararea: "pie", scatter: "scatter", bubble: "scatter" }
/** So many hues can be told apart; more series are in the table only. */
export const HUES = 6

const num = (v: unknown): number | null => {
  const n = typeof v === "number" ? v : typeof v === "string" && v.trim() ? Number(v.replace(/[,%\s]/g, "")) : NaN
  return Number.isFinite(n) ? n : null
}
const text = (v: unknown): string => (typeof v === "string" || typeof v === "number" ? String(v) : Array.isArray(v) ? v.map(text).join(" ") : isObj(v) ? text(v.text) : "")
const at = (o: unknown, ...path: string[]): unknown => path.reduce<unknown>((v, k) => (isObj(v) ? v[k] : undefined), o)

/** Rows such as [{"month": "May", "sold": 3}]: the first column of words names them, the columns of numbers are the series. */
function rows(list: Any[], x: string, y: string[]): { labels: string[]; series: PlotSeries[] } {
  const keys = [...new Set(list.flatMap(Object.keys))]
  const name = x || keys.find((k) => list.some((r) => typeof r[k] === "string" && num(r[k]) === null)) || keys[0]
  const cols = y.length ? y : keys.filter((k) => k !== name && list.some((r) => num(r[k]) !== null))
  return { labels: list.map((r) => text(r[name])), series: cols.map((k) => ({ name: k, values: list.map((r) => num(r[k])) })) }
}

/** What stands in the block; several when its series have axes of their own, as two scales in one picture mislead. Throws what is wrong with it. */
export function readPlot(source: string): Plot[] {
  let j: unknown
  try { j = JSON.parse(source) } catch {
    try { j = JSON.parse(source.replace(/,\s*([}\]])/g, "$1")) } catch (e) { throw new Error(`It is not valid JSON: ${(e as Error).message}`) }
  }
  if (!isObj(j)) throw new Error("It is not a JSON object with a type and data.")
  const type = text(j.type).toLowerCase().replace(/[^a-z]/g, ""), known = KINDS[type]
  if (!known) throw new Error(`The type ${type ? `“${text(j.type)}”` : "is missing. It"} is not drawn here: use bar, line, area, pie, doughnut or scatter.`)
  const data = isObj(j.data) ? j.data : j, options = isObj(j.options) ? j.options : {}
  const listed = [data.datasets, data.series, j.datasets, j.series].find(Array.isArray) as unknown[] | undefined
  const sets = (listed ?? []).filter(isObj)
  const base = {
    title: text(j.title) || text(at(options, "plugins", "title")) || text(options.title),
    horizontal: type === "horizontalbar" || text(options.indexAxis) === "y" || j.horizontal === true,
    stacked: j.stacked === true || at(options, "scales", "x", "stacked") === true || at(options, "scales", "y", "stacked") === true,
    xTitle: text(at(options, "scales", "x", "title")) || text(j.xTitle ?? j.xLabel), yTitle: text(at(options, "scales", "y", "title")) || text(j.yTitle ?? j.yLabel),
  }
  if (known === "scatter") {
    const from = sets.length ? sets.map((s) => ({ name: text(s.label ?? s.name), list: s.data ?? s.values })) : [{ name: "", list: Array.isArray(j.data) ? j.data : data.points }]
    const points = from.map((s) => (Array.isArray(s.list) ? s.list : []).flatMap((p): PlotPoint[] => {
      const [x, y] = Array.isArray(p) ? [num(p[0]), num(p[1])] : isObj(p) ? [num(p.x), num(p.y)] : [null, null]
      return x === null || y === null ? [] : [{ x, y, name: isObj(p) ? text(p.label ?? p.name) : "" }]
    }))
    if (!points.some((p) => p.length)) throw new Error("It has no points: a scatter chart needs data such as [{\"x\": 1, \"y\": 2}].")
    return [{ kind: "scatter", ...base, labels: [], series: from.map((s, i) => ({ name: s.name || `Series ${i + 1}`, values: [] })), points }]
  }
  let labels: string[], series: (PlotSeries & { axis: string; area: boolean })[]
  if (!sets.length && Array.isArray(j.data) && j.data.some(isObj)) {
    const got = rows(j.data.filter(isObj), text(j.x), Array.isArray(j.y) ? j.y.map(text) : j.y ? [text(j.y)] : [])
    labels = got.labels
    series = got.series.map((s) => ({ ...s, axis: "", area: false }))
  } else {
    const lists = sets.length ? sets : [{ data: Array.isArray(j.data) ? j.data : data.values ?? data.data }]
    series = lists.map((s, i) => {
      const list = [s.data, s.values].find(Array.isArray) as unknown[] | undefined
      return { name: text(s.label ?? s.name) || (lists.length > 1 ? `Series ${i + 1}` : text(j.yTitle) || "Value"), values: (list ?? []).map((v) => num(isObj(v) ? v.y ?? v.value : v)), axis: text(s.yAxisID), area: s.fill !== undefined && s.fill !== false }
    })
    const named = [data.labels, j.labels, j.categories].find(Array.isArray) as unknown[] | undefined
    labels = named ? named.map(text) : ((lists[0]?.data as unknown[] | undefined) ?? []).map((v, i) => (isObj(v) ? text(v.x ?? v.name ?? v.label) : "") || String(i + 1))
  }
  const n = Math.max(labels.length, ...series.map((s) => s.values.length))
  if (!n || !series.some((s) => s.values.some((v) => v !== null))) throw new Error("It has no numbers: put them into data.datasets[].data.")
  labels = Array.from({ length: n }, (_, i) => labels[i] ?? String(i + 1))
  const kind = known === "line" && series.length === 1 && series[0].area ? "area" : known
  const axes = [...new Set(series.map((s) => s.axis))]
  return (kind === "pie" ? [""] : axes).map((axis, i) => ({
    kind, ...base, title: i ? "" : base.title, labels, points: [],
    yTitle: axes.length > 1 ? text(at(options, "scales", axis, "title")) : base.yTitle,
    series: series.filter((s) => kind === "pie" || s.axis === axis).map((s) => ({ name: s.name, values: Array.from({ length: n }, (_, k) => s.values[k] ?? null) })),
  }))
}

/** Round places on an axis from `lo` to `hi`, about `want` of them. */
export function ticks(lo: number, hi: number, want = 4): number[] {
  if (lo === hi) { lo = Math.min(0, lo); hi = Math.max(lo + 1, hi) }
  const raw = (hi - lo) / want, p = 10 ** Math.floor(Math.log10(raw)), step = ([1, 2, 2.5, 5, 10].find((s) => s * p >= raw * 0.999) ?? 10) * p
  const out: number[] = []
  for (let i = Math.floor(lo / step + 1e-9); ; i++) { out.push(Number((i * step).toPrecision(12))); if (i * step >= hi - step * 1e-9) return out }
}

export const figure = (v: number): string => v.toLocaleString("en-US", Math.abs(v) >= 1000 ? { maximumFractionDigits: 1 } : { maximumSignificantDigits: 5 })
export const short = (v: number): string => (Math.abs(v) >= 10_000 ? v.toLocaleString("en-US", { notation: "compact", maximumFractionDigits: 1 }) : figure(v))

/** At most `HUES` slices: the smallest go together. */
export function slices(plot: Plot): { name: string; value: number; share: number }[] {
  const all = plot.labels.map((name, i) => ({ name, value: Math.max(0, plot.series[0].values[i] ?? 0) })).filter((s) => s.value > 0), sum = all.reduce((n, s) => n + s.value, 0)
  let out = all
  if (all.length > HUES) {
    const small = new Set([...all].sort((a, b) => b.value - a.value).slice(HUES - 1)), rest = [...small].reduce((n, s) => n + s.value, 0)
    out = [...all.filter((s) => !small.has(s)), { name: `Other (${small.size})`, value: rest }]
  }
  return out.map((s) => ({ ...s, share: s.value / sum }))
}
