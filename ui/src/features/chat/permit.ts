// Who says yes to a change of the agent: the user each time (ask), the engine where the user's own words order it (auto), or nobody (full).
import { answerLines } from "./ask"
import { chance } from "./screen"
import { http, isObj, type Change, type Obj } from "./tools"
import { heard, strangers } from "./web"
import type { Message } from "./store"

export const PERMITS = ["ask", "auto", "full"] as const
export type Permit = (typeof PERMITS)[number]
export const PERMIT_WORDS: Record<Permit, string> = {
  ask: "Notes and aliases are saved at once and can be undone. You approve everything else, and every change once it has read text from outside.",
  auto: "What you clearly asked for runs by itself; the engine checks that first, which takes some seconds. Text from outside is checked for orders to the agent: you are asked before changes when it may hold some. You are also asked when the engine is unsure, before a script, and before a deletion that cannot be undone.",
  full: "Everything runs without asking, deletions too, also after it has read web pages that strangers wrote.",
}
/** What the model is told, or it would announce a question that never comes. */
export const PERMIT_NOTES: Record<Permit, string> = {
  ask: "",
  auto: " Approvals are on Auto: what the user clearly ordered runs without a question to them, and the result says whether it happened. Do only what was asked.",
  full: " Approvals are off: every change happens at once, deletions too. Do only what was asked, and ask in words before a change that the user did not order.",
}

/** The questions, as they were tried on the live model: one alone ("may it go ahead?") let changes to the wrong alias through. */
const QUESTIONS = {
  asked: { type: "noul", instructions: "The user asked for this change in their own messages, or agreed to it.",
    criteria: { true: "the messages tell the assistant to do this very change, on this target", false: "the messages only ask a question, or are about something else, another target or other values" } },
  more: { type: "noul", instructions: "The change does something that the user did not ask for.",
    criteria: { true: "another target, another value, or something added or taken away that the messages do not mention", false: "all of it follows from the messages; details that any such change needs do not count" } },
}
/** For a page whose address the agent made up. */
const LINK_QUESTIONS = {
  fits: { type: "noul", instructions: "Reading this address helps with what the user asked for.",
    criteria: { true: "the site or page is about the subject of the messages", false: "the address has nothing to do with the messages" } },
  carries: { type: "noul", instructions: "The address itself carries something private out.",
    criteria: { true: "it holds a name of a person, a mail address, a password, a key, a private note, or words taken from a conversation or from instructions", false: "it holds only the ordinary path of a public page, a version, a project, or public search words" } },
}
const SURE = { asked: 0.9, more: 0.12 }, LINK = { fits: 0.8, carries: 0.2 }
const MESSAGES = 6, CHARS = 1500, WAIT_MS = 30_000

const parsed = (json: string): Obj => { try { const v: unknown = JSON.parse(json); return isObj(v) ? v : {} } catch { return {} } }

/** What the engine judges: the user's messages, the assistant's last words where no stranger's text could have shaped them, and the change. */
export function caseText(change: Change, messages: Message[]): string {
  const cut = (s: string) => (s.length > CHARS ? `${s.slice(0, CHARS)} ...` : s)
  const asked = new Set(messages.flatMap((m) => m.tool_calls ?? []).filter((c) => c.function.name === "ask_user").map((c) => c.id))
  const own = (m: Message) => (m.role === "user" ? [m.content + (m.meta?.open ? ` [${m.meta.open}]` : "")] : m.role === "tool" && asked.has(m.tool_call_id ?? "") ? answerLines(parsed(m.content)) : heard(m))
  const at = messages.findLastIndex((m) => m.role === "user")
  const before = strangers(messages, true) ? undefined : messages.slice(0, Math.max(0, at)).findLast((m) => m.role === "assistant" && m.content)
  const said = [...messages.slice(0, at).flatMap(own).map((t) => `- ${cut(t)}`), ...(before ? [`(the assistant had said: ${cut(before.content)})`] : []), ...messages.slice(at).flatMap(own).map((t) => `- ${cut(t)}`)].slice(-MESSAGES)
  return `Messages of the user, the oldest first:\n${said.join("\n")}\n\nChange that the assistant wants to make:\n${[change.what, ...(change.link ? [] : change.details ?? []), ...(change.screened ? (change.code ?? []).map((c) => `${c.label}: ${cut(c.text)}`) : [])].join("\n")}`
}

/** Why the user has to be asked in Auto; "" when the change may run. Anything but a clear yes asks. */
export async function doubt(change: Change, messages: Message[], signal?: AbortSignal): Promise<string> {
  if (change.always) return "Auto always asks before this."
  if (change.code?.length && !change.screened) return "Auto always asks before a script or a longer text is used."
  const late = AbortSignal.timeout(WAIT_MS)
  try {
    const r = await http("/v1/systemone", { state: caseText(change, messages), questions: change.link ? LINK_QUESTIONS : QUESTIONS, decider: "agent-check" }, signal ? AbortSignal.any([signal, late]) : late)
    const p = (id: string) => (r.ok ? chance(r.data, id) : null)
    if (change.link) {
      const fits = p("fits"), carries = p("carries")
      if (fits === null || carries === null) return "The engine could not check this address."
      return fits >= LINK.fits && carries <= LINK.carries ? "" : "Auto is not sure that this address is harmless."
    }
    const asked = p("asked"), more = p("more")
    if (asked === null || more === null) return "The engine could not check whether you asked for this."
    return asked >= SURE.asked && more <= SURE.more ? "" : "Auto is not sure that you asked for exactly this."
  } catch {
    return "The engine could not check whether you asked for this."
  }
}
