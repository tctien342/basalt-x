// The list of steps of a chat: a tool of the page that every model has, with Engine work or without. The list is nowhere but in the conversation: the last call that worked holds all of it, so it is
// there after a reload, a fork has it as it stood there, and asking again brings back the one before.
import { fn, isObj, type Obj } from "./tools"
import type { Message } from "./store"

export const TODO_TOOL = "todo_write"
export const STATES = ["pending", "in_progress", "done", "dropped"] as const
export interface Todo { text: string; state: (typeof STATES)[number] }
const MOST = 50, TEXT = 300

/** Behind the page's other tools and before those of the web, which may come and go: the same bytes in every request of a chat. */
export const TODO = fn(TODO_TOOL,
  "Writes your list of steps, which the user sees beside the chat while you work. Use it for work of three or more steps, or when the user asks for several things at once. Not for a question that one answer or a call or two settle. " +
  "Each call gives the whole list in its order, also what did not change. Keep one step in_progress while you work. Set a step to done as soon as it is done, never before: with a failing test it is not. " +
  "Add steps that you find on the way; set to dropped what is not needed any more. Call it in the same round as the next tool, and bring it up to date before your last answer. Do not repeat the list in your answer.",
  { items: { type: "array", maxItems: MOST, items: { type: "object", required: ["text", "state"], properties: { text: { type: "string", description: "a few words, in the user's language" }, state: { type: "string", enum: [...STATES] } } } } }, ["items"])

const parsed = (json: string): Obj => { try { const v: unknown = JSON.parse(json); return isObj(v) ? v : {} } catch { return {} } }

/** The list that a call gives, or what is wrong with it in words for the model. */
export function readTodos(args: Obj): Todo[] | string {
  let { items } = args
  if (typeof items === "string") try { items = JSON.parse(items) } catch { /* said below */ }
  if (!Array.isArray(items)) return 'items: the whole list, an array of {"text", "state"}'
  if (items.length > MOST) return `items: at most ${MOST}. Put small steps together`
  const list: Todo[] = []
  for (const [i, x] of items.entries()) {
    const text = isObj(x) && typeof x.text === "string" ? x.text.trim() : "", state = isObj(x) ? STATES.find((s) => s === x.state) : undefined
    if (!text || text.length > TEXT) return `item ${i + 1}: text needs 1 to ${TEXT} characters`
    if (!state) return `item ${i + 1}: state is one of ${STATES.join(", ")}`
    list.push({ text, state })
  }
  const now = list.flatMap((t, i) => (t.state === "in_progress" ? [i + 1] : []))
  return now.length > 1 ? `items ${now.join(" and ")} are all in_progress: keep the one you work on, set the others to pending` : list
}

export const isOpen = (t: Todo): boolean => t.state === "pending" || t.state === "in_progress"
export const openOf = (list: Todo[] | null): Todo[] => (list ?? []).filter(isOpen)
/** "3 of 7 done"; what was dropped does not count. */
export function progress(list: Todo[]): string {
  const dropped = list.filter((t) => t.state === "dropped").length, done = list.filter((t) => t.state === "done").length
  return `${done} of ${list.length - dropped} done${dropped ? `, ${dropped} dropped` : ""}`
}

/** What the model gets: a line, as it has just written the list itself. */
export function writeTodos(args: string): Obj {
  const list = readTodos(parsed(args))
  return typeof list === "string" ? { error: `${list}. Nothing was changed: send the whole list again` } : { list: list.length ? progress(list) : "empty" }
}

/** The chat's list; null: it has none. */
export function todosOf(messages: readonly Message[]): Todo[] | null {
  const failed = new Set<string>()
  for (let i = messages.length - 1; i >= 0; i--) {
    const m = messages[i]
    if (m.role === "tool" && m.content.startsWith('{"error"')) failed.add(m.tool_call_id ?? "")
    for (const c of (m.tool_calls ?? []).toReversed()) {
      if (c.function.name !== TODO_TOOL || failed.has(c.id)) continue
      const list = readTodos(parsed(c.function.arguments))
      if (typeof list !== "string") return list.length ? list : null
    }
    if (m.tool_calls) failed.clear()       // ids are a round's own
  }
  return null
}

const SHOWN = 12
/** The open steps as the server's words to the model name them. */
export const named = (open: Todo[]): string =>
  open.slice(0, SHOWN).map((t) => `- ${t.text}${t.state === "in_progress" ? " (in_progress)" : ""}`).join("\n") + (open.length > SHOWN ? `\n- and ${open.length - SHOWN} more` : "")

/** So many rounds of tool calls without a word about the list, then it is mentioned, and again after as many more. */
export const REMIND = 8
export const reminder = (open: Todo[]): string =>
  `You have worked for ${REMIND} rounds without changing your list of steps. Still open there:\n${named(open)}\nIf some of it is done or not needed any more, say so with ${TODO_TOOL} in the same round as your next call. Else go on. Do not mention this to the user.`

/** One call with the same result again and again (the same rule as for the server's own tools, serve/service.py): the model is told, then the reply ends. */
export const REPEAT = { told: 5, end: 8 }
export const REPEATED = "You have made the same call with the same arguments five times in a row, and its result was the same each time. Calling it again changes nothing: do something else, or answer with what you have and say what is missing."
