// The tool calls of a chat for the panel beside it: those of the page (tool_calls) and those that the engine ran itself (meta.steps), the newest first. `tree.ts` makes the timeline of them. No React.
import type { PrivateCall, PrivateStep } from "@/api/types"
import { argsOf, toolName } from "@/features/requests/trace"
import type { Job } from "./folder"
import type { Live, Message, State, ToolCall } from "./store"
import { TODO_TOOL } from "./todo"
import { parse, toolLine } from "./words"

export type Doing = "approval" | "answer" | "running" | "queued" | "background" | "done" | "failed" | "declined" | "stopped" | "ended"
export const DOING: Record<Doing, string> = { approval: "Needs your yes", answer: "Asks you", running: "Running", queued: "Queued", background: "In the background", done: "Done", failed: "Failed", declined: "Declined", stopped: "Stopped", ended: "Ended" }
/** Of these something may still come. "Ended": how it went is not known, as the server was started anew since. */
const ACTIVE: Doing[] = ["approval", "answer", "running", "background", "queued"]

/** A call. `line`: in words, for one of the page; an `own` one of the engine is put in words where it is drawn. */
export interface Call { key: string; name: string; args: string; own: boolean; line?: string; doing: Doing; /** It took so long. */ seconds?: number; /** So long took the round of several calls that it was in. */ round?: number; /** It began then, by this page's clock in ms, and is not over. */ since?: number; result?: string; cut?: number; /** A command ended with this code, which is not always a failure. */ exit?: number }
/** `told`: here the page or the engine said something to the model (todo.ts). */
export type Row = Call | { key: string; told: "remind" | "repeat" }
/** What may still change, in this order. */
export const isActive = (r: Row): r is Call => "doing" in r && ACTIVE.includes(r.doing)
export const urgent = (a: Call, b: Call): number => ACTIVE.indexOf(a.doing) - ACTIVE.indexOf(b.doing)

const EXIT = /"exit":\s*(-?[1-9]\d*)/
/** The time of one call of a round stands first or last in its result; the text of a file in it has its quotes escaped. */
const MS = /^\{"ms":(\d+)[,}]|,"ms":(\d+)\}$/
const JOB = /"job":\s*"([0-9a-f]{6})"/
/** They only ask for, or bring, what another call gave. */
const QUIET = new Set(["internal_job", "internal_thinking"])

/** Of several calls in a round each has its own time, or none that is known. */
function took(s: PrivateStep, c: PrivateCall): Pick<Call, "seconds" | "round"> {
  if (s.ms === null) return {}
  if (s.calls.length < 2) return { seconds: s.ms / 1000 }
  const m = c.result?.match(MS)
  return { round: s.ms / 1000, seconds: m ? Number(m[1] ?? m[2]) / 1000 : undefined }
}

/** How a job ended that the engine does not know any more: a later step brought its result. */
function ended(steps: PrivateStep[]): Map<string, PrivateCall> {
  const out = new Map<string, PrivateCall>()
  for (const s of steps) for (const c of s.calls) {
    const id = c.job ?? (c.tool === "internal_job" && !/"status":\s*"running"/.test(c.result ?? "") ? String(argsOf(c.args)?.job ?? "") : "")
    if (id) out.set(id, c)
  }
  return out
}

/** `began`: when the reply was asked for that runs; undefined: it is over. */
function ownRows(key: string, steps: PrivateStep[], jobs: readonly Job[], over: Map<string, PrivateCall>, began?: number): Row[] {
  return steps.flatMap((s, i): Row[] => [
    ...s.calls.flatMap((c, k): Row[] => {
      if (QUIET.has(c.tool) || c.job) return []
      const exit = c.tool === "internal_bash" ? EXIT.exec(c.result ?? "")?.[1] : undefined
      const row = { key: `${key}s${i}.${k}`, name: toolName(c.tool), args: c.args, own: true, result: c.result, cut: c.cut, ...(exit ? { exit: Number(exit) } : {}) }, job = c.result === undefined ? undefined : JOB.exec(c.result)?.[1]
      if (job && /"status":\s*"running"/.test(c.result!)) {
        const now = jobs.find((j) => j.id === job), end = over.get(job)
        if (now?.state === "running") return [{ ...row, doing: "background", since: Date.now() - now.seconds * 1000, result: undefined }]
        // it has just been said to run, and the folder was not asked since
        if (!now && !end && began !== undefined) return [{ ...row, doing: "background", since: began + s.at_s * 1000, result: undefined }]
        return [{ ...row, doing: now ? now.state : !end ? "ended" : end.ok === false ? "failed" : end.result === undefined ? "stopped" : "done", seconds: now?.seconds, result: end?.result, cut: end?.cut }]
      }
      if (s.ms === null && began !== undefined) return [{ ...row, doing: "running", since: began + s.at_s * 1000 }]
      return [{ ...row, doing: c.ok === false ? "failed" : s.ms === null && c.result === undefined ? "stopped" : "done", ...took(s, c) }]
    }),
    ...(s.reminded ? [{ key: `${key}s${i}r`, told: "remind" as const }] : []),
  ])
}

/** Of a result, which never changes: a long reply has hundreds, and each new one draws the list again. */
const known = new WeakMap<Message, Call>()
const pageRow = (key: string, call: ToolCall, doing: Doing, more: Partial<Call> = {}): Call =>
  ({ key, name: call.function.name, args: call.function.arguments, own: false, line: toolLine(call.function.name, call.function.arguments, null).text.replace(/…$/, ""), doing, ...more })

/** What is over or stands still, the newest first. Once for a list of messages: a long reply has hundreds. */
export function past(messages: readonly Message[], jobs: readonly Job[]): Row[] {
  const out: Row[] = [], results = new Map<string, Message>(), over = ended(messages.flatMap((m) => m.meta?.steps ?? []))
  for (let i = messages.length - 1; i >= 0; i--) {
    const m = messages[i]
    if (m.role === "tool") results.set(m.tool_call_id ?? "", m)
    const told = m.meta?.told?.why
    if (told === "remind" || told === "repeat") out.push({ key: `${i}r`, told })
    if (m.role !== "assistant") continue
    for (const [k, c] of [...(m.tool_calls ?? []).entries()].toReversed()) {
      const got = results.get(c.id)
      if (!got || c.function.name === TODO_TOOL) continue          // without a result it is at work: `active`
      let row = known.get(got)
      if (!row) {
        const line = toolLine(c.function.name, c.function.arguments, parse(got.content))
        known.set(got, row = { ...pageRow("", c, line.tone === "ok" ? "done" : line.tone === "failed" ? "failed" : "declined"), line: line.text, seconds: got.meta?.ms === undefined ? undefined : got.meta.ms / 1000, result: got.content })
      }
      out.push({ ...row, key: `${i}c${k}` })
    }
    if (m.tool_calls) results.clear()         // ids are a round's own
    out.push(...ownRows(`${i}`, m.meta?.steps ?? [], jobs, over).toReversed())
  }
  return out
}

type Now = Pick<State, "messages" | "cards" | "questions" | "busy"> & Pick<Live, "steps" | "tool" | "began">
/** What the reply that runs is at, the newest first. */
export function active({ messages, steps = [], tool, began, cards, questions, busy }: Now, jobs: readonly Job[]): Row[] {
  if (!busy) return []
  const at = messages.findLastIndex((m) => m.role === "assistant"), calls = messages[at]?.tool_calls ?? [], got = new Set(messages.slice(at + 1).map((m) => m.tool_call_id))
  const page = calls.flatMap((c, k): Row[] => {
    if (got.has(c.id) || c.function.name === TODO_TOOL) return []
    const mine = tool?.id === c.id, doing: Doing = cards.some((x) => x.id === c.id) ? "approval" : mine && questions ? "answer" : mine || (tool && c.function.name.startsWith("web_")) ? "running" : "queued"
    return [pageRow(`${at}c${k}`, c, doing, doing === "running" ? { since: began } : {})]
  })
  return [...page, ...(tool ? [] : ownRows(`${messages.length}`, steps, jobs, ended(steps), began)).toReversed()]
}
