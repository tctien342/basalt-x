/** The owner's Python function that prepares rows (serve/prepare.py, /v1/scripts). */
import { int } from "@/lib/format"

/** What the rows are for, and of which source, job or dataset. */
export interface Place { for: "pack" | "lora"; source?: string; job?: string; repo?: string; config?: string; split?: string }
export interface Script { text: string; sha: string; workers: number }
export interface Counts { in: number; out: number; left_out: number; failed: number; errors: { row: number; error: string }[] }
export interface Try extends Partial<Counts> {
  sha: string; at: number; error: string | null; seconds?: number; refused?: Record<string, number>
  check?: { kept: number; dropped: Record<string, number>; why: string | null; shape?: "facts" | "text" | null }
  rows: { before: Record<string, unknown>; after: Record<string, unknown>[]; error: string | null }[]
}
export interface Draft {
  version: number; text: string; sha: string; by: "owner" | "agent" | null; at: number | null; last: Try | null
  kept: Script | null; problem: string | null; workers: { min: number; max: number; default: number }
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
