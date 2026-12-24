/** The code blocks of a flow: the owner's Python between a source and the training (serve/blocks.py, serve/prepare.py, /v1/scripts). */
import { duration, int, tokens } from "@/lib/format"

/** What the rows are for, and of which source, job or dataset. */
/** `at`: behind the facts that a model picked from a source, not before them. */
export interface Place { for: "pack" | "lora"; at?: "facts"; source?: string; job?: string; repo?: string; config?: string; split?: string }
/** `batch`: rows that a block with prepare_rows(rows) gets at a time, 0: all. `asks`: of a block that asks a model, how often a row and all rows may. */
export interface Block { id: string; name: string; text: string; sha?: string; workers: number; batch?: number; asks?: { row: number; run: number }; off?: boolean }
/** `read`: rows taken from the source at most. */
export interface Script { blocks: Block[]; sha: string; read?: number | null }
/** What ask() cost. `kept`: answers from before; `seconds`: the model's own, one after the other; `side`: calls side by side; `rows`: made rows with an answer in them. */
export interface Asked { calls: number; kept: number; tokens: [number, number]; seconds: number; side: number; rows: number; by: { model: string; at: string; answers: number }[] }
export interface Counts { in: number; out: number; left_out: number; failed: number; errors: { block?: string; row: number; error: string }[]; asked?: Asked; /** It ended early: as many rows had come out as were wanted. */ enough?: boolean }
export type Row = Record<string, unknown>
/** A row, or a batch of `of` rows with the first few in `before`, and what became of it: `made` rows, the first few in `after`. */
/** `from`: of rows that went in together, which of `before` each of `after` was; null: a new one. */
export interface Passed { before: Row | Row[]; of: number; made: number; after: Row[]; from?: (number | null)[]; error: string | null }
/** `reused`: rows whose result was there from an earlier run. */
export interface BlockRun extends Counts { id: string; reused: number; seconds: number; done: boolean; rows: Passed[] }
/** `block`: the one that ended it. */
export interface Try extends Partial<Counts> {
  sha: string; at: number; error: string | null; block?: string | null; seconds?: number; refused?: Record<string, number>; blocks?: BlockRun[]
  check?: { kept: number; dropped: Record<string, number>; why: string | null; shape?: "facts" | "text" | null }
  rows: { before: Row; after: Row[]; error: string | null }[]
}
/** The last run over everything, or the one that goes on. */
export interface Run { at: number; sha: string; over: boolean; error: string | null; block: string | null; blocks: BlockRun[] }
interface Range { min: number; max: number; default: number }
export interface Draft {
  version: number; blocks: Block[]; read?: number | null; sha: string; by: "owner" | "agent" | null; at: number | null; last: Try | null; run?: Run | null
  /** The blocks that a change of the assistant's replaced, until the owner writes. */ before?: Pick<Script, "blocks" | "read"> | null; /** The first rows, when asked for. */ rows?: Row[]
  kept: Script | null; problem: string | null; workers: Range; batch: Range; asks: { row: Range; run: Range }
}
export interface ReadyBlock { id: string; name: string; group: string; what: string; text: string; batch?: number; asks?: Block["asks"] }
/** Without an id it is a ready-made one, which stays. */
export interface Flow { id?: string; name: string; blocks: Omit<Block, "id">[]; at?: number }
export interface Ready { blocks: ReadyBlock[]; flows: Flow[] }

export const BLOCKS_MAX = 20

export const RETURNS: Record<Place["for"] | NonNullable<Place["at"]>, string> = {
  facts: "Each row is a fact that a model picked from the source. Give it back as it is, change its fact, answer, subject or question, or leave it out. Keep its id, by which it is found again. Its line on the page must still bear it out, and it is sorted and checked like the others.",
  pack: "At the end a finished fact has subject and answer, and a question with the subject in it or a sentence as fact. Anything longer has text and, if wanted, title, and a model picks the facts from it.",
  lora: "At the end each row has messages (role and content) or text.",
}
export const CODE = "prepare(row) returns None to leave the row out, a dict, or a list of dicts. prepare_rows(rows) gets several rows and returns those that go on."
const list = (dropped: Record<string, number> = {}) => Object.entries(dropped).sort((a, b) => b[1] - a[1]).map(([why, n]) => `${int(n)} because ${why}`).join("; ")

/** "20 rows in, 18 out, 1 left out, 1 failed" */
export const countsText = (c: Partial<Counts>): string => `${int(c.in ?? 0)} ${c.in === 1 ? "row" : "rows"} in, ${int(c.out ?? 0)} out, ${int(c.left_out ?? 0)} left out, ${int(c.failed ?? 0)} failed${c.enough ? ", the rest was not needed" : ""}`
/** What our own checks say of the rows that came out. */
export function checkText(t: Try): string {
  if (!t.check) return ""
  if (t.check.why) return `Nothing can be used as it is: ${t.check.why}.`
  const out = list(t.check.dropped)
  return `The checks take ${int(t.check.kept)} of ${int(t.out ?? 0)}.${out ? ` Left out: ${out}.` : ""}`
}

/** The blocks of a script, also of one from before there were blocks: {text, workers, asks}. */
export const every = (s: Script | null | undefined): Block[] => (s ? s.blocks ?? [{ id: "b1", name: "", ...(s as unknown as Omit<Block, "id" | "name">) }] : [])
/** What makes a block another one for the server: not its name or how many processes it has. */
const core = (b: Block) => JSON.stringify([b.text, b.batch ?? null])
/** Whether these blocks were tried as they are and may go to work. */
export const isTried = (d: Draft, blocks: Block[], read?: number | null): boolean => {
  const on = (some: Block[]) => some.filter((b) => !b.off).map(core).join("\n")
  return on(blocks) === on(d.blocks) && (read ?? null) === (d.read ?? null) && d.last?.sha === d.sha && !d.last.error && !d.last.check?.why
}

/** Whether the text asks a model (as serve/blocks.py sees it). */
export const asksModel = (text: string): boolean => /\bask\b/.test(text)
/** Whether it takes several rows at a time. */
export const takesMany = (text: string): boolean => /^(async )?def prepare_rows\b/m.test(text)
/** The part of a script that a request carries. */
export const sent = (s: Pick<Script, "blocks" | "read">) => ({ blocks: every(s as Script).map(({ id, name, text, workers, batch, asks, off }) => ({ id, name, text, workers, ...(batch !== undefined ? { batch } : {}), ...(asks ? { asks } : {}), ...(off ? { off } : {}) })), ...(s.read ? { read: s.read } : {}) })
/** An id that no block has yet. */
export const freeId = (blocks: Block[]): string => { let n = 1; while (blocks.some((b) => b.id === `b${n}`)) n++; return `b${n}` }
export const blockName = (b: Block, n: number): string => b.name || `Block ${n + 1}`

/** Who answered in how many rows, after a run. */
export const askedText = (a?: Asked): string => (a?.rows ? `${int(a.rows)} of them with answers of ${a.by.map((b) => (b.at === "this engine" ? b.model : `${b.model} at ${b.at}`)).join(" and ")}` : "")
/** What ask() cost in a try, and what that means for `rows` rows. */
export function costText(t: Partial<Counts>, rows?: number, most?: number): { text: string; over: boolean } | null {
  const a = t.asked, n = a?.by.reduce((sum, b) => sum + b.answers, 0) ?? 0
  if (!a || !n || !t.in) return null
  const all = rows ? Math.ceil((n / t.in) * rows) : 0
  return {
    text: `${int(n)} ${n === 1 ? "answer" : "answers"} of ${a.by.map((b) => b.model).join(" and ")}${a.kept ? `, ${int(a.kept)} of them kept from before` : ""}: ${tokens(a.tokens[0])} tokens read, ${tokens(a.tokens[1])} written.`
      + (all ? ` For ${int(rows!)} rows about ${int(all)} questions, ${tokens(((a.tokens[0] + a.tokens[1]) / n) * all)} tokens and ${duration(((a.seconds / n) * all) / a.side)}, ${int(a.side)} at once.` : ""),
    over: !!most && all > most,
  }
}

export interface Line { mark: "+" | "-" | " "; text: string }
/** The lines of `b`, with those of `a` that are gone. */
export function diffLines(a: string, b: string): Line[] {
  const x = a.split("\n"), y = b.split("\n")
  let head = 0, tail = 0
  while (head < x.length && head < y.length && x[head] === y[head]) head++
  while (tail < x.length - head && tail < y.length - head && x[x.length - 1 - tail] === y[y.length - 1 - tail]) tail++
  const p = x.slice(head, x.length - tail), q = y.slice(head, y.length - tail)
  // the longest common lines from (i, j) on
  const best = Array.from({ length: p.length + 1 }, () => new Uint16Array(q.length + 1))
  for (let i = p.length - 1; i >= 0; i--) for (let j = q.length - 1; j >= 0; j--) best[i][j] = p[i] === q[j] ? best[i + 1][j + 1] + 1 : Math.max(best[i + 1][j], best[i][j + 1])
  const same = (text: string): Line => ({ mark: " ", text }), out = x.slice(0, head).map(same)
  let i = 0, j = 0
  while (i < p.length || j < q.length) {
    if (i < p.length && j < q.length && p[i] === q[j]) { out.push(same(p[i])); i++; j++ }
    else if (i < p.length && (j === q.length || best[i + 1][j] >= best[i][j + 1])) out.push({ mark: "-", text: p[i++] })
    else out.push({ mark: "+", text: q[j++] })
  }
  return [...out, ...x.slice(x.length - tail).map(same)]
}

export interface BlockChange { id: string; name: string; what: "new" | "gone" | "changed" | "moved" | "off" | "on" | "settings"; lines: Line[] }
/** What differs between two flows, block by block. */
export function diffBlocks(a: Block[], b: Block[]): BlockChange[] {
  const was = new Map(a.map((x) => [x.id, x])), order = (some: Block[], other: Block[]) => some.filter((x) => other.some((y) => y.id === x.id)).map((x) => x.id)
  const before = order(a, b), after = order(b, a), out: BlockChange[] = []
  b.forEach((now, n) => {
    const old = was.get(now.id), say = (what: BlockChange["what"], lines: Line[] = []) => out.push({ id: now.id, name: blockName(now, n), what, lines })
    if (!old) return say("new", diffLines("", now.text).filter((l) => l.mark === "+"))
    if (old.text !== now.text) say("changed", diffLines(old.text, now.text))
    if (!!old.off !== !!now.off) say(now.off ? "off" : "on")
    if (before.indexOf(now.id) !== after.indexOf(now.id)) say("moved")
    if (old.text === now.text && JSON.stringify([old.name, old.workers, old.batch, old.asks]) !== JSON.stringify([now.name, now.workers, now.batch, now.asks])) say("settings")
  })
  a.forEach((old, n) => { if (!b.some((x) => x.id === old.id)) out.push({ id: old.id, name: blockName(old, n), what: "gone", lines: diffLines(old.text, "").filter((l) => l.mark === "-") }) })
  return out
}

/** What waits for the owner in a draft: a change of the assistant's not taken yet, or (`taken`) blocks that are not those in use (`used`: their sha). */
export function blocksWaiting(draft: Draft, used?: string | null): { changes: BlockChange[]; taken: boolean } | null {
  if (draft.before) { const changes = diffBlocks(draft.before.blocks, draft.blocks); return changes.length ? { changes, taken: false } : null }
  return draft.version && draft.sha !== used && draft.blocks.some((b) => !b.off && b.text.trim()) ? { changes: [], taken: true } : null
}

/* A line NAME = value at the top of a block is a setting: shown as a field, written back into its line. */
export interface Setting { name: string; label: string; value: string | number | boolean; hint: string; column: boolean }
const SETTING = /^([A-Z][A-Z0-9_]*) = ("(?:[^"\\\n]|\\.)*"|-?\d+(?:\.\d+)?|True|False)[ \t]*(?:# *(.*))?$/
const COLUMNS = /^(COLUMN|SUBJECT|ANSWER|PROMPT|SYSTEM|TITLE|KEY|BY)$/
const words = (name: string) => { const s = name.toLowerCase().replaceAll("_", " "); return s[0].toUpperCase() + s.slice(1) }
const python = (v: Setting["value"]) => (typeof v === "boolean" ? (v ? "True" : "False") : typeof v === "number" ? String(v) : JSON.stringify(v))
export function settingsOf(text: string): Setting[] {
  const out: Setting[] = []
  for (const line of text.split("\n")) {
    if (/^(async )?def |^class /.test(line)) break
    const m = SETTING.exec(line)
    if (!m) continue
    let value: Setting["value"]
    try { value = m[2] === "True" ? true : m[2] === "False" ? false : JSON.parse(m[2]) } catch { continue }       // a Python escape that JSON has not
    out.push({ name: m[1], label: words(m[1]), value, hint: m[3] ?? "", column: COLUMNS.test(m[1]) })
  }
  return out.filter((s) => out.filter((o) => o.name === s.name).length === 1)       // set twice: only the code says which one counts
}
export const withSetting = (text: string, name: string, value: Setting["value"]): string => {
  let done = false
  return text.split("\n").map((line) => {
    const m = done ? null : SETTING.exec(line)
    if (m?.[1] !== name) return line
    done = true
    return `${name} = ${python(value)}${m[3] ? `  # ${m[3]}` : ""}`
  }).join("\n")
}

/** The columns of these rows, in their order. */
export const columnsOf = (rows: Row[]): string[] => [...new Set(rows.flatMap((r) => Object.keys(r)))].filter((c) => c !== "by")
const NAMES: Record<string, RegExp> = { SUBJECT: /title|name|subject|entity/i, TITLE: /title|name|subject/i, ANSWER: /answer|output|response|completion|assistant|target/i, PROMPT: /question|prompt|instruction|input|query|user/i, KEY: /^id$|key|_id$/i }
/** A ready-made block for these rows: its columns are filled in with the likeliest ones. `made`: the blocks before it that come with it, whose own columns are right as they are. */
export function fitted(text: string, rows: Row[], made = ""): string {
  const names = columnsOf(rows), length = (c: string) => rows.reduce((n, r) => n + (typeof r[c] === "string" ? (r[c] as string).length : Array.isArray(r[c]) ? JSON.stringify(r[c]).length : 0), 0)
  if (!names.length) return text
  const longest = names.reduce((a, b) => (length(b) > length(a) ? b : a))
  return settingsOf(text).filter((s) => s.column && s.value !== "" && !names.includes(String(s.value)) && !made.includes(JSON.stringify(s.value)))
    .reduce((t, s) => { const to = s.name === "COLUMN" ? longest : names.find((c) => NAMES[s.name]?.test(c)); return to ? withSetting(t, s.name, to) : t }, text)
}

/** The block that does what the chosen columns say, to begin a flow with: nobody has to write down again what was picked already. */
export function startBlock(of: Place["for"], columns: Partial<Record<string, string>>): Omit<Block, "id">[] {
  const q = (name?: string) => JSON.stringify(name), sq = (name = "") => `'${name.replace(/[\\']/g, "\\$&")}'`, c = columns, block = (name: string, body: string) => [{ name, text: `def prepare(row):\n${body}`, workers: 8 }]
  if (c.messages) return c.messages === "messages" ? [] : block(of === "lora" ? "Make chats" : "Make facts", `    return {**row, "messages": row[${q(c.messages)}]}\n`)
  if (of === "lora") return c.user && c.assistant ? block("Make chats", `    return {**row, "messages": [\n${c.system ? `        {"role": "system", "content": row[${q(c.system)}]},\n` : ""}        {"role": "user", "content": ${c.input ? `f"{row[${sq(c.user)}] or ''}\\n\\n{row[${sq(c.input)}] or ''}".strip()` : `row[${q(c.user)}]`}},\n        {"role": "assistant", "content": row[${q(c.assistant)}]},\n    ]}\n`) : []
  const pairs = (["subject", "relation", "question", "answer", "title", "text"] as const).filter((k) => c[k] && c[k] !== k)
  if (!pairs.length && !c.relation) return []
  if (c.relation && !c.question) return block("Make facts", `    if not row[${q(c.subject)}] or not row[${q(c.relation)}]:\n        return None\n    return {"subject": row[${q(c.subject)}], "question": f"{row[${sq(c.subject)}]}: {row[${sq(c.relation)}]}?", "answer": row[${q(c.answer)}]}\n`)
  return block(c.text ? "Make texts" : "Make facts", `    return {**row, ${pairs.filter((k) => k !== "relation").map((k) => `"${k}": row[${q(c[k])}]`).join(", ")}}\n`)
}
