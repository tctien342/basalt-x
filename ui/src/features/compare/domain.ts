// What a comparison is made of, and how the code is found in a reply. No React.
import type { Model } from "@/features/chat/store"
import type { Line } from "@/features/script/domain"
import type { Kind } from "./kinds"
import type { By, Check, Order, RunState, Was, Why } from "./wire"

export { NOTES, type Kind } from "./kinds"
export const KINDS: { value: Kind; label: string }[] = [{ value: "text", label: "Text" }, { value: "html", label: "HTML" }, { value: "svg", label: "SVG" }]

/** `effort` "": as the alias has it. */
export interface Pick { model: string; effort: string }
export const FEWEST = 2, MOST = 6
/** How often each alias answers the same prompt. */
export const TIMES = [1, 2, 3]

export type State = "waits" | "reads" | "thinks" | "writes" | "checks" | "paused" | "done" | "stopped" | "failed"
export const isOver = (s: State): boolean => s === "done" || s === "stopped" || s === "failed"

/** Tokens, counted by the engine; what is not known is left out. Time and speed are not here on purpose: they tell of the server and the moment, not of the alias. Only a comparison that measures has a speed, see `Speed`. */
export interface Figures { /** All it put out. */ tokens?: number; thought?: number; answer?: number; prompt?: number }
/** What an alias spent on an answer: `tokens` over all its tries, `thought` and `answer` of the first one, `more` for the retries. */
export interface Spent extends Figures { more?: number }
/** How fast the first try of an answer was written while nothing else ran. */
export interface Speed { /** Tokens a second, by the engine's own time; null: there is no clean number, `why` says it. */ rate: number | null; why: string | null; /** How often it gave way to something else. */ interrupted: number; /** Seconds from asking to its first token. */ first: number | null; /** Of the prompt: read, and still had by the engine. */ read: number | null; reused: number | null }
/** Of all answers of an alias that have one. */
export interface Speeds { median: number | null; low: number | null; high: number | null; of: number }
/** What the speed was measured on. `mixed`: it changed in between, these are the last ones. */
export interface Measured { cards: string[]; pack: string; release: string; mixed: boolean }
export const rateSaid = (rate: number): string => `${rate.toFixed(1)} t/s`
export const measuredOn = (m: Measured): string => [m.cards.join(" + "), m.pack, m.release && `release ${m.release}`].filter(Boolean).join(", ")
export const interruptedSaid = (n: number): string => (n ? `Interrupted ${n === 1 ? "once" : n === 2 ? "twice" : `${n} times`}` : "")
/** One try at an answer; `check` null: a text, or not checked yet. */
export interface Try extends Mended { text: string; thinking: string; figures: Figures; check: Check | null }
/** How a retry was made. `by` null: the first try, or a text; "file": it was written again in full. */
export interface Mended { by: "patch" | "file" | null; /** What the alias wrote as changes. Never a page: `text` is the whole file they led to. */ patch: string; /** How many places they changed, once they are in the file. */ places: number | null; /** How many of them did not fit and were left out. */ leftOut: number | null; /** What a reader said was wrong with the try before, when this one was asked for by hand. */ said?: string | null }
export interface Side extends Mended { /** What its changes had led to, when they did not do and the same retry writes the whole file: it stays to be seen until that shows something. */ drawn?: string; /** What the server calls it. */ n: number; state: State; text: string; thinking: string; figures: Spent; /** Of this try alone. */ own: Figures; check: Check | null; /** The tries before this one: faulty, or a reader had them mended. */ earlier: Try[]; /** How many retries it may have, when one was asked for by hand. */ retries?: number; /** It was checked, and is still faulty after all its retries. */ faulty?: boolean; /** Why it failed, or was cut off. */ why?: string; /** Why it stands still; `busy`: one that is measured waits until nothing else runs, before it begins or in its middle; `limit`: it rests for a while, its state stays what it was. */ held?: "hand" | "request" | "busy" | "limit"; speed: Speed | null; /** Why it was asked again from its start. */ anew?: "restart" | "dropped" | "skipped"; /** What of its alias was not any more as when the comparison was made. */ changed?: string[]; /** It ended at its token limit, so its count is no fair one. */ cut?: boolean; /** Counts its beginnings, so that a page is drawn anew; a retry is none. */ go: number }
/** A file that goes with the prompt, by its number. */
export interface Kept { name: string; type: string; size: number; file: number }
export interface Run {
  id: string; title: string; state: RunState; why: Why; /** In the queue; null when it does not wait. */ place: number | null; by: By; /** Seconds. */ at: number; kind: Kind; prompt: string; /** What went behind the prompt. */ note: string; files: Kept[]
  /** How often each alias was asked. */ times: number; way: Order; /** With `way` "measured": of each alias, in the order of `columns`. */ speeds: (Speeds | null)[]; measured: Measured | null; temperature: number | null; /** What the engine found for each round, behind the prompt of its answers; null: not yet, or of before there were any. */ keywords: string[][] | null; /** How often a faulty page or drawing goes back to its alias. */ retries: number; /** The model that was served, for the signature of its picture. */ model?: string; pack?: string; /** The model it waits for, when that is not in use. */ waitsFor?: string
  /** The aliases as they were asked, with the avatar they had. `base`, `pack`: of one that was added while another was in use. */ columns: (Pick & { avatar?: string; was?: Was; base?: string; pack?: string })[]
  /** Round after round: the first answer of every alias, then the second ones. */ sides: Side[]
  /** The columns from left to right, by the place of their alias in a round. */ order: number[]; hidden: boolean
}
/** The model that wrote the answers of a column, and its pack. */
export const writerOf = (run: globalThis.Pick<Run, "columns" | "model" | "pack">, column: number) => { const { base = run.model ?? "", pack = run.pack ?? "" } = run.columns[column]; return { base: base.split("/").at(-1)!, pack: pack.split("/").at(-1)!.replace(/\.(gguf|basalt)$/, "") } }
/** What tells them apart: for each its model, or its pack where the model is the same; "" when nothing does. */
export function apartBy(all: ReturnType<typeof writerOf>[]): string[] {
  const k = (["base", "pack"] as const).find((k) => new Set(all.map((w) => w[k])).size > 1)
  return all.map((w) => (k ? w[k] : ""))
}
/** It goes on by itself, now or when its turn comes. */
export const isOpen = (s: RunState): boolean => s === "queued" || s === "running" || s === "paused"
/** Where in `sides` the answer of a column in a round stands. */
export const sideAt = (run: globalThis.Pick<Run, "order">, place: number, round: number): number => round * run.order.length + run.order[place]
/** The longest answer of all: every bar of a comparison is drawn on this scale. */
export const scaleOf = (run: globalThis.Pick<Run, "sides">): number => Math.max(1, ...run.sides.map((s) => s.figures.tokens ?? 0))
export const RETRIES = [0, 1, 2, 3, 4, 5]
const times = (n: number) => `${n} ${n === 1 ? "retry" : "retries"}`
/** `because`: why it could not be checked to its end. */
export interface Verdict { said: string; end: "once" | "mended" | "partly" | "faulty"; because?: string }
/** How a page or drawing came through its checks; null while it is not over, for a text and for one that was stopped. */
export function verdictOf(s: globalThis.Pick<Side, "state" | "check" | "earlier" | "faulty">): Verdict | null {
  const n = s.earlier.length
  if (s.faulty) return { said: n ? `Failed after ${times(n)}` : "Faulty, not sent back", end: "faulty" }
  if (s.state !== "done" || !s.check) return null
  if (s.check.sound === null) return { said: `Not fully checked${n ? ` after ${times(n)}` : ""}`, end: "partly", because: s.check.gaps.length ? `uses ${s.check.gaps.join(", ").replace(/, ([^,]*)$/, " and $1")}` : undefined }
  return n ? { said: `Sound after ${times(n)}`, end: "mended" } : { said: "Sound at once", end: "once" }
}
/** "2 sound at once, 1 after retries, 1 failed": what there is of them. */
export const tally = (t: Record<Verdict["end"], number>): string => {
  const said = [t.once && `${t.once} sound at once`, t.mended && `${t.mended} ${t.once ? "" : "sound "}after retries`, t.partly && `${t.partly} not fully checked`, t.faulty && `${t.faulty} failed`].filter(Boolean)
  return said.join(", ")
}
export function tallyOf(sides: readonly Side[]): string {
  const t = { once: 0, mended: 0, partly: 0, faulty: 0 }
  for (const s of sides) { const v = verdictOf(s); if (v) t[v.end]++ }
  return tally(t)
}
/** The answer with a whole file in any case: while a retry writes its changes, or was stopped there, that of the try before. */
export const withFile = (s: Side): Side => (s.text.trim() || !s.earlier.length ? s : { ...s, text: s.earlier[s.earlier.length - 1].text })
/** The name of a file, out of words: "tra-sua-coder". */
export const slug = (t: string, most = 40): string => t.normalize("NFD").replace(/[\u0300-\u036f]/g, "").replace(/đ/gi, "d").toLowerCase().replace(/[^a-z0-9]+/g, "-").slice(0, most).replace(/^-|-$/g, "")
/** An answer as a file, with the whole page or drawing in any case; null when it has nothing. `whose`: its alias, or its letter while the names are hidden. */
export function fileOf(s: Side, kind: Kind, title: string, whose: string, round: number): { name: string; text: string; type: string } | null {
  const text = withFile(s).text, code = codeOf(text, kind, false), name = [slug(title) || "comparison", slug(whose), round ? String(round + 1) : ""].filter(Boolean).join("-")
  if (!text.trim()) return null
  if (!code) return { name: `${name}.md`, text, type: "text/markdown" }
  return kind === "svg" ? { name: `${name}.svg`, text: named(code), type: "image/svg+xml" } : { name: `${name}.html`, text: code, type: "text/html" }
}

/** So much is told to the alias at most; the server takes no more. */
export const SAID_MAX = 4000
const line = (t: string, most = 160) => (t.length > most ? `${t.slice(0, most)}…` : t)
/** What is known to be wrong with a page or drawing, as it is told to its alias: what the server's check found, and what went wrong in this browser with the code round it. "" when nothing is. */
export function reportOf(check: Check | null, here: { text: string; lines: number[] } | undefined, code: string): string {
  const out = (check?.errors ?? []).map((e) => [`${e.text}${e.line === null ? "" : ` (line ${e.line}${e.source ? `: ${e.source}` : ""})`}`, ...(e.stack ?? []).slice(1, 5).map(([by, at]) => `called from ${by ? `${by}, ` : ""}line ${at}`)].join("\n")), bare = (t: string) => t.replace(/^Uncaught\s+|\s*\(line \d+\)$/g, "").trim()
  if (here && !check?.errors.some((e) => bare(e.text) === bare(here.text))) {
    const rows = code.trimStart().split("\n"), [at, ...calls] = here.lines.filter((n) => n <= rows.length)
    out.push([`When it runs in a browser: ${line(here.text.trim(), 500)}`,
      ...(at ? Array.from({ length: 5 }, (_, i) => at - 2 + i).filter((n) => rows[n - 1]?.trim()).map((n) => `${n === at ? ">" : " "} ${n} | ${line(rows[n - 1])}`) : []),
      ...calls.map((n) => `called from line ${n}: ${line(rows[n - 1].trim())}`)].join("\n"))
  }
  return out.join("\n\n").slice(0, SAID_MAX - 500)
}
export const placesSaid = (n: number, leftOut?: number | null): string => `${n} ${n === 1 ? "place" : "places"} changed${leftOut ? `, ${leftOut} did not fit` : ""}`
/** The changes of a patch as lines that go and lines that come, also while it is still written. */
export function changesOf(patch: string): Line[] {
  const out: Line[] = [], lines = patch.split("\n")
  if (/^[<=>]{1,7}[ A-Z]*$/.test(lines[lines.length - 1])) lines.pop()                       // a mark that is only half there
  let mark: Line["mark"] = " "
  for (const text of lines) {
    if (/^<{5,} ?SEARCH\s*$/.test(text)) { if (out.length) out.push({ mark: " ", text: "…" }); mark = "-" }
    else if (mark === "-" && /^={5,}\s*$/.test(text)) mark = "+"
    else if (/^>{5,} ?REPLACE\s*$/.test(text)) mark = " "
    else if (mark !== " ") out.push({ mark, text })
  }
  return out
}
/** An answer as it was at one of its tries, from 0; the last one is the answer itself. */
export const atTry = (s: Side, k: number): Side => (k >= s.earlier.length ? s : { ...s, ...s.earlier[k], drawn: undefined, own: s.earlier[k].figures, earlier: s.earlier.slice(0, k), state: "done", held: undefined, why: undefined, faulty: false })
/** The middle of some figures and how far they lie apart; null when there is none. */
export function spread(all: (number | undefined)[]): { mean: number; low: number; high: number } | null {
  const v = all.filter((x) => x !== undefined)
  return v.length ? { mean: v.reduce((a, b) => a + b) / v.length, low: Math.min(...v), high: Math.max(...v) } : null
}

export const EXAMPLES: Record<Kind, { title: string; about: string; prompt: string }[]> = {
  text: [
    { title: "Explain it to a child", about: "Tiếng Việt, plain words", prompt: "Giải thích cho một em bé 8 tuổi vì sao trời xanh mà hoàng hôn lại đỏ. Dùng một ví dụ trong nhà, dưới 150 chữ." },
    { title: "A riddle with a catch", about: "Reasoning", prompt: "Three switches outside a closed room, three lamps inside. You may enter the room once. How do you find out which switch belongs to which lamp? Then say what changes if the lamps are LEDs that stay cold." },
    { title: "Write a hard email", about: "Tiếng Việt, tone", prompt: "Viết email cho khách hàng báo dự án trễ hai tuần vì lỗi của bên mình. Nhận lỗi rõ ràng, không đổ lỗi, đưa ra kế hoạch mới có mốc ngày, tối đa 180 chữ." },
    { title: "Review this function", about: "Code", prompt: "Find every bug in this Python function and give a corrected version with a short reason for each change:\n\ndef merge(intervals):\n    out = []\n    for s, e in intervals:\n        if out and s < out[-1][1]:\n            out[-1][1] = e\n        else:\n            out.append((s, e))\n    return out" },
  ],
  html: [
    { title: "A coffee shop's page", about: "Tiếng Việt, layout and type", prompt: "Trang giới thiệu một quán cà phê nhỏ ở Đà Lạt: ảnh bìa vẽ bằng CSS, câu chuyện của quán, thực đơn có giá, giờ mở cửa. Phong cách ấm, chữ đẹp, xem tốt trên điện thoại." },
    { title: "Solar system", about: "Canvas and motion", prompt: "An animated solar system on a canvas: the eight planets on their orbits with believable relative speeds, a slider for the pace, and the planet's name when the pointer is over it." },
    { title: "Pomodoro timer", about: "A tool that works", prompt: "A pomodoro timer with start, pause and reset, a ring that empties, a list of tasks one can add and tick off, and a count of the rounds done today." },
    { title: "Dashboard", about: "Dense data", prompt: "Bảng điều khiển bán hàng một ngày của chuỗi trà sữa 5 chi nhánh: 4 số chính, biểu đồ theo giờ vẽ bằng SVG, bảng món bán chạy, bộ lọc theo chi nhánh hoạt động được. Dữ liệu giả hợp lý." },
  ],
  svg: [
    { title: "A pelican on a bicycle", about: "The classic", prompt: "A pelican riding a bicycle." },
    { title: "Lantern street in Hội An", about: "Tiếng Việt, a scene", prompt: "Phố cổ Hội An buổi tối: dãy nhà mái ngói, đèn lồng nhiều màu soi xuống mặt sông, một chiếc thuyền nhỏ." },
    { title: "A set of icons", about: "Precision", prompt: "Six line icons in a 3 by 2 grid with the same stroke and corner style: calendar, cloud upload, lock, bell, chart, paper plane." },
    { title: "How a heat pump works", about: "A diagram with labels", prompt: "A labelled diagram of how a heat pump works in winter: the loop with evaporator, compressor, condenser and expansion valve, arrows for the flow, warm and cold in two colours." },
  ],
}

/** "A", "B", ... for the column at this place while the names are hidden. */
export const letter = (place: number): string => String.fromCharCode(65 + place)
/** The numbers 0..n-1 in a random order, never the one it was. */
export function shuffled(was: readonly number[], random: () => number = Math.random): number[] {
  if (was.length < 2) return [...was]
  for (;;) {
    const out = [...was]
    for (let i = out.length - 1; i > 0; i--) { const k = Math.floor(random() * (i + 1)); [out[i], out[k]] = [out[k], out[i]] }
    if (out.some((v, i) => v !== was[i])) return out
    random = Math.random
  }
}

/** The first two worth a comparison: the model's own alias and the next one that is served; the same one with and without thinking when it is alone. */
export function firstPicks(models: readonly Model[]): Pick[] {
  const [one, two] = models
  if (!one) return []
  return [{ model: one.id, effort: "" }, two ? { model: two.id, effort: "" } : { model: one.id, effort: "none" }]
}

const FENCE = /^ {0,3}(`{3,}|~{3,})[ \t]*([\w+.-]*)[^\n]*$/
const MARKUP = new Set(["", "html", "htm", "xhtml", "xml", "svg", "text", "txt"])
const WHOLE = /<(?:!doctype\s+html|html)\b/i

/** Every page in the text, in its order. `open`: the end has not come yet. */
function pages(text: string, writing: boolean): { code: string; open: boolean }[] {
  const out: { code: string; open: boolean }[] = []
  let at = 0
  while (at < text.length) {
    const end = text.indexOf("\n", at), stop = end < 0 ? text.length : end, line = text.slice(at, stop), fence = FENCE.exec(line)
    if (fence) {
      if (end < 0) break                                    // the line of the fence itself is not whole
      const from = end + 1, close = new RegExp(`^ {0,3}${fence[1][0]}{${fence[1].length},}[ \\t]*$`, "gm")
      close.lastIndex = from
      let shut = close.exec(text)
      const body = text.slice(from), whole = WHOLE.test(body.slice(0, 400))
      // a fence inside a page (in a script, say) is no end of it: that comes after </html>
      if (whole && shut) {
        const last = text.toLowerCase().indexOf("</html>", from), first = shut
        while (shut && (last < 0 || shut.index < last)) shut = close.exec(text)
        if (!shut && !writing) shut = first
      }
      // what may become the closing fence is not part of the page yet
      const code = shut ? text.slice(from, shut.index) : writing ? body.replace(/(?:^|\n)[ \t]*(?:`+|~+)[ \t]*$/, "") : body
      if (MARKUP.has(fence[2].toLowerCase()) && /^\s*</.test(code)) out.push({ code: code.trimEnd(), open: !shut })
      if (!shut) break
      at = shut.index + shut[0].length + 1
    } else if (/^\s*<(?:!doctype\s+html|html)\b/i.test(line)) {
      const last = text.toLowerCase().indexOf("</html>", at)
      out.push({ code: last < 0 ? text.slice(at) : text.slice(at, last + 7), open: last < 0 })
      if (last < 0) break
      at = last + 7
    } else at = stop + 1
  }
  return out
}

/** The drawings in the text; a mention such as `<svg>` in a sentence is none. */
function drawings(text: string): { code: string; open: boolean }[] {
  const out: { code: string; open: boolean }[] = [], begin = /(?:^|\n)[ \t]*<svg[\s>]|<svg\s+[a-z:-]+\s*=/gi, tag = /<(\/?)svg\b[^>]*?(\/?)>/gi
  for (let m = begin.exec(text); m; m = begin.exec(text)) {
    const from = text.indexOf("<", m.index)
    let deep = 0, end = -1
    tag.lastIndex = from
    for (let t = tag.exec(text); t; t = tag.exec(text)) {
      if (t[1]) deep--
      else if (!t[2]) deep++
      if (deep <= 0) { end = t.index + t[0].length; break }
    }
    out.push({ code: end < 0 ? text.slice(from).replace(/\n[ \t]*(?:`+|~+)[ \t]*$/, "") : text.slice(from, end), open: end < 0 })
    if (end < 0) break
    begin.lastIndex = end
  }
  return out
}

/**
 * The page or drawing in a reply, "" for none. While it is written this is the first one, and each answer goes on from the one before, so it can be drawn as it comes.
 * Of a finished reply it is the longest: some models write a sketch first.
 */
export function codeOf(text: string, kind: Kind, writing: boolean): string {
  const found = kind === "svg" ? drawings(text) : kind === "html" ? pages(text, writing) : []
  if (writing) return found[0]?.code ?? ""
  return found.reduce((best, f) => (f.code.length > best.length ? f.code : best), "")
}

/** A drawing as a file of its own has to say that it is one. */
const named = (svg: string) => (/^<svg\b[^>]*\sxmlns\s*=/i.test(svg) ? svg : svg.replace(/^<svg\b/i, '<svg xmlns="http://www.w3.org/2000/svg"'))
/** Browsers draw a careless SVG inside a page, but not as a file of its own: what they would say then. */
export function fileFault(svg: string): string {
  if (typeof DOMParser === "undefined") return ""
  const bad = new DOMParser().parseFromString(named(svg), "image/svg+xml").querySelector("parsererror")
  return bad ? /error on line[^\n]*/i.exec(bad.textContent ?? "")?.[0] ?? "it is not well-formed" : ""
}

/** The level as it is written on the page. */
export const levelName = (effort: string): string => (effort === "none" ? "No thinking" : effort === "xhigh" ? "XHigh" : effort.charAt(0).toUpperCase() + effort.slice(1))
