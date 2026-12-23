/** The owner's Python function that prepares rows (serve/prepare.py, /v1/scripts). */
import { duration, int, tokens } from "@/lib/format"

/** What the rows are for, and of which source, job or dataset. */
export interface Place { for: "pack" | "lora"; source?: string; job?: string; repo?: string; config?: string; split?: string }
/** `asks`: of a script that asks a model, how often a row and all rows may. */
export interface Script { text: string; sha: string; workers: number; asks?: { row: number; run: number } }
/** What ask() cost. `kept`: answers from before; `seconds`: the model's own, one after the other; `side`: calls side by side; `rows`: made rows with an answer in them. */
export interface Asked { calls: number; kept: number; tokens: [number, number]; seconds: number; side: number; rows: number; by: { model: string; at: string; answers: number }[] }
export interface Counts { in: number; out: number; left_out: number; failed: number; errors: { row: number; error: string }[]; asked?: Asked }
export interface Try extends Partial<Counts> {
  sha: string; at: number; error: string | null; seconds?: number; refused?: Record<string, number>
  check?: { kept: number; dropped: Record<string, number>; why: string | null; shape?: "facts" | "text" | null }
  rows: { before: Record<string, unknown>; after: Record<string, unknown>[]; error: string | null }[]
}
interface Range { min: number; max: number; default: number }
export interface Draft {
  version: number; text: string; sha: string; by: "owner" | "agent" | null; at: number | null; last: Try | null
  /** The text that a change of the assistant's replaced, until the owner writes. */ before?: string | null; /** The first rows, when asked for. */ rows?: Record<string, unknown>[]
  kept: Script | null; problem: string | null; workers: Range; asks: { row: Range; run: Range }
}

const START: Record<Place["for"], { label: string; text: string }[]> = {
  pack: [
    { label: "Rename columns", text: `def prepare(row):
    # one fact: the name that wakes it, a short answer, a question with the name in it
    return {
        "subject": row["title"],
        "question": f"Who wrote {row['title']}?",
        "answer": row["author"],
    }
` },
    { label: "Cut and leave out", text: `import re

def prepare(row):
    text = re.sub(r"\\s+", " ", row["text"]).strip()
    if len(text) < 200:
        return None  # left out
    return {"title": row.get("title", ""), "text": text[:8000]}
` },
    { label: "One row to several", text: `def prepare(row):
    # one fact for every column that is filled in
    out = []
    for column in ("author", "year", "publisher"):
        if row.get(column):
            out.append({
                "subject": row["title"],
                "question": f"What is the {column} of {row['title']}?",
                "answer": str(row[column]),
            })
    return out
` },
    { label: "Ask a model", text: `ANSWER = {"type": "object", "properties": {
    "question": {"type": "string"}, "answer": {"type": "string"}},
    "required": ["question", "answer"], "additionalProperties": False}

def prepare(row):
    got = ask(
        "Ask one question about this text that has the name "
        f"{row['title']} in it, with an answer of a few words.\\n\\n{row['text'][:4000]}",
        schema=ANSWER,
    )
    return {"subject": row["title"], **got}
` },
  ],
  lora: [
    { label: "Rename columns", text: `def prepare(row):
    return {"messages": [
        {"role": "user", "content": row["question"]},
        {"role": "assistant", "content": row["answer"]},
    ]}
` },
    { label: "Cut and leave out", text: `def prepare(row):
    answer = row["answer"].strip()
    if row.get("language") != "vi" or len(answer) < 50:
        return None  # left out
    return {"messages": [
        {"role": "user", "content": row["question"]},
        {"role": "assistant", "content": answer[:4000]},
    ]}
` },
    { label: "One row to several", text: `def prepare(row):
    # each question of the row becomes a chat of its own
    return [
        {"messages": [
            {"role": "user", "content": pair["q"]},
            {"role": "assistant", "content": pair["a"]},
        ]}
        for pair in row["pairs"]
    ]
` },
    { label: "Ask a model", text: `def prepare(row):
    short = ask(f"Say this in one sentence:\\n\\n{row['answer'][:4000]}", max_tokens=200)
    return {"messages": [
        {"role": "user", "content": row["question"]},
        {"role": "assistant", "content": short},
    ]}
` },
  ],
}
export const templates = (of: Place["for"]) => START[of]

export const RETURNS: Record<Place["for"], string> = {
  pack: "It returns None to leave the row out, a dict, or a list of dicts. A finished fact has subject and answer, and a question with the subject in it or a sentence as fact. Anything longer has text and, if wanted, title, and a model picks the facts from it.",
  lora: "It returns None to leave the row out, a dict, or a list of dicts, each with messages (role and content) or text.",
}
const list = (dropped: Record<string, number> = {}) => Object.entries(dropped).sort((a, b) => b[1] - a[1]).map(([why, n]) => `${int(n)} because ${why}`).join("; ")

/** "20 rows in, 18 out, 1 left out, 1 failed" */
export const countsText = (c: Partial<Counts>): string => `${int(c.in ?? 0)} ${c.in === 1 ? "row" : "rows"} in, ${int(c.out ?? 0)} out, ${int(c.left_out ?? 0)} left out, ${int(c.failed ?? 0)} failed`
/** What our own checks say of the rows it made. */
export function checkText(t: Try): string {
  if (!t.check) return ""
  if (t.check.why) return `Nothing can be used as it is: ${t.check.why}.`
  const out = list(t.check.dropped)
  return `The checks take ${int(t.check.kept)} of ${int(t.out ?? 0)}.${out ? ` Left out: ${out}.` : ""}`
}
/** Whether this text was tried and may go to work. */
export const isTried = (d: Draft, text: string): boolean => text === d.text && d.last?.sha === d.sha && !d.last.error && !d.last.check?.why

/** Whether the text asks a model (as serve/prepare.py sees it). */
export const asksModel = (text: string): boolean => /\bask\b/.test(text)
/** The part of a script that a request carries. */
export const sent = (s: Script) => ({ text: s.text, workers: s.workers, ...(s.asks ? { asks: s.asks } : {}) })
/** Who answered in how many rows, after a run. */
export const askedText = (a?: Asked): string => (a?.rows ? `${int(a.rows)} of them with answers of ${a.by.map((b) => (b.at === "this engine" ? b.model : `${b.model} at ${b.at}`)).join(" and ")}` : "")
/** What ask() cost in a try, and what that means for `rows` rows. */
export function costText(t: Try, rows?: number, most?: number): { text: string; over: boolean } | null {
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
