// Questions of the agent to the user (ask_user): several at once, answered together or skipped. No React.
import type { Obj } from "./tools"

// not from tools.ts, which reads the limits below while it loads: whichever of the two came first, the other would be half there
const isObj = (v: unknown): v is Obj => !!v && typeof v === "object" && !Array.isArray(v)

export interface Option { label: string; description?: string }
export interface Question { question: string; options: Option[]; multiple: boolean }
/** What the user chose, and wrote beside it. Neither: this one was left open. */
export interface Answer { chosen: string[]; text: string }

export const QUESTIONS_MAX = 5, OPTIONS_MAX = 6
const TEXT_MAX = 2000

/** The questions of a call, or what is wrong with them. */
export function questionsOf(args: Obj): Question[] | string {
  const given = args.questions
  if (!Array.isArray(given) || !given.length || given.length > QUESTIONS_MAX) return `questions: 1 to ${QUESTIONS_MAX}`
  const out: Question[] = []
  for (const [i, q] of given.entries()) {
    if (!isObj(q) || typeof q.question !== "string" || !q.question.trim()) return `questions[${i}].question: a text`
    const options = q.options === undefined ? [] : q.options
    if (!Array.isArray(options) || options.length > OPTIONS_MAX || options.length === 1) return `questions[${i}].options: none, or 2 to ${OPTIONS_MAX}`
    const rows = options.map((o) => (typeof o === "string" ? { label: o } : isObj(o) && typeof o.label === "string" ? { label: o.label, ...(typeof o.description === "string" ? { description: o.description } : {}) } : { label: "" }))
    if (rows.some((o) => !o.label.trim()) || new Set(rows.map((o) => o.label)).size < rows.length) return `questions[${i}].options: each with a label of its own`
    out.push({ question: q.question.trim(), options: rows, multiple: q.multiple === true })
  }
  return out
}

export const answered = (a: Answer) => a.chosen.length > 0 || !!a.text.trim()

/** What the model reads. A question left open says so, or it would be guessed at. */
export function answersOf(questions: Question[], answers: Answer[] | null): Obj {
  if (!answers || !answers.some(answered)) return { skipped: true, message: "The user did not answer. Go on with the safest sensible choice and say which it is, or stop here if there is none." }
  return { answers: questions.map((q, i) => (answered(answers[i]) ? { question: q.question, ...(answers[i].chosen.length ? { chosen: answers[i].chosen } : {}), ...(answers[i].text.trim() ? { text: answers[i].text.trim().slice(0, TEXT_MAX) } : {}) }
    : { question: q.question, left_open: true })) }
}

/** The user's own words in a result of ask_user, a line for each answer: they count like a message of theirs (permit.ts). */
export function answerLines(result: Obj): string[] {
  return (Array.isArray(result.answers) ? result.answers : []).filter(isObj).filter((a) => !a.left_open)
    .map((a) => `(asked: ${String(a.question)}) ${[...(Array.isArray(a.chosen) ? a.chosen.map(String) : []), ...(a.text ? [String(a.text)] : [])].join("; ")}`)
}
