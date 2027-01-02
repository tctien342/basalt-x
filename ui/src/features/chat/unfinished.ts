// A reply ended by itself, and steps of its list are open. Does it wait for the user, did it only forget the list, or did it stop too early? The decision model is asked one question; whatever is not
// clear leaves the chat alone, as a model that goes on by itself when the user was asked something is worse than a list that is behind. No page here: ui/dev/end-check.ts measures it.
export type End = "waits" | "forgot" | "unfinished"

/** On since it was measured (ui/dev/end-check.ts, 2 January 2027): of 40 endings that want a nudge Agnes finds 36 and Flash-Next 29, and none of 20 that wait is nudged. The chat's settings have the switch. */
export const GO_ON = true
/** The likeliest answer must have `sure`, and that the user is waited for at most `waits`. */
export const SURE = { sure: 0.9, waits: 0.1 }
/** So often for one question of the user, and not again when it brought nothing. */
export const NUDGES = 2
export const WAIT_MS = 2000
const ANSWER = 2400, ITEMS = 12

export const QUESTION = {
  end: {
    type: "choice",
    instructions: "The assistant's reply has ended, but its list still has open steps. Why did it end here?",
    criteria: {
      waits: "The next move is the user's: the reply asks them something, offers a choice, or cannot go on without their answer, approval, file, key or access.",
      forgot: "The reply reports the work as finished, the open steps included; only the list was not brought up to date. A closing offer of something extra does not change that.",
      unfinished: "Steps are really left, and the assistant could do them now by itself: it announces them, describes a plan, or reports only a part of the work, and asks the user nothing.",
    },
  },
}

/** What the decision model reads. Of a long answer its start and, above all, its end. */
export function endState(open: { text: string; state: string }[], answer: string): string {
  const text = answer.trim(), cut = text.length > ANSWER ? `${text.slice(0, ANSWER / 4)}\n[...]\n${text.slice(-ANSWER * 3 / 4)}` : text
  return `Open steps of the assistant's list:\n${open.slice(0, ITEMS).map((t) => `- ${t.text}${t.state === "in_progress" ? " (it was working on this one)" : ""}`).join("\n")}\n\nThe assistant's reply:\n${cut}`
}

/** From what /v1/systemone answers. Null: not clear. */
export function endOf(data: unknown, limits = SURE): End | null {
  const row = (data as { answers?: { end?: { probabilities?: Record<string, number> } } } | null)?.answers?.end?.probabilities
  if (!row) return null
  const [best, p] = Object.entries(row).sort((a, b) => b[1] - a[1])[0] ?? []
  if (!best || !(p! >= limits.sure)) return null
  return best === "waits" ? "waits" : (row.waits ?? 1) <= limits.waits && (best === "forgot" || best === "unfinished") ? best : null
}

export const nudge = (end: "forgot" | "unfinished", open: string, tool: string): string =>
  end === "forgot" ? `Your list of steps still has open ones, though your answer says that the work is done:\n${open}\nBring the list up to date with one call of ${tool} and write nothing else: the user has your answer already. A step that is not really done stays open.`
  : `You ended your reply, but steps of your list are open:\n${open}\nGo on with the next one now. If something keeps you from it, say what, and set the list right with ${tool}. Do not repeat what you have said already.`
