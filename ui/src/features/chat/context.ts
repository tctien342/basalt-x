// How much of its context a conversation takes, and what takes it. The engine's own count is known at the end of each request; what came since, and the parts, are worked out from the characters. No React.
import type { ContextView, PrivateStep } from "@/api/types"
import { LANES } from "@/features/models/context"
import type { Live, Message } from "./store"

export interface Part { id: string; name: string; tokens: number; color: string }
/** What the alias's prompt begins with (GET /v1/lora/aliases/<name>/prompt). */
export interface Block { name: string; tokens: number }

/** Characters in a token, until this chat's own replies say it. */
const USUAL = 3.6

interface Sizes { asked: number; files: number; thought: number; said: number; tools: number; /** Files whose text only the server knows. */ unread: number }
const none = (): Sizes => ({ asked: 0, files: 0, thought: 0, said: 0, tools: 0, unread: 0 })

/** What the server's own tools gave back during a reply; the engine's count at its end has the calls, not this. */
export const resultsIn = (steps: readonly PrivateStep[] | undefined): number => (steps ?? []).reduce((n, s) => n + (s?.calls ?? []).reduce((k, c) => k + (c.result?.length ?? 0) + (c.cut ?? 0), 0), 0)
const argsIn = (steps: readonly PrivateStep[] | undefined): number => (steps ?? []).reduce((n, s) => n + (s?.calls ?? []).reduce((k, c) => k + c.args.length, 0), 0)

const known = new WeakMap<Message, Sizes>()       // a message that changes is a new object (threads.ts)
function sizeOf(m: Message): Sizes {
  const had = known.get(m)
  if (had) return had
  const s = none()
  if (m.role === "user") s.asked = m.content.length
  else if (m.role === "tool") s.tools = m.content.length
  else {
    s.said = m.content.length
    s.thought = m.reasoning_content?.length ?? 0
    s.tools = (m.tool_calls ?? []).reduce((n, c) => n + c.function.name.length + c.function.arguments.length, 0) + resultsIn(m.meta?.steps) + argsIn(m.meta?.steps)
  }
  for (const f of m.files ?? []) {
    if (/^text\/|json|xml|javascript/.test(f.type) && f.url) s.files += f.size
    else if (f.url || f.later) s.unread++
  }
  known.set(m, s)
  return s
}
const sum = (all: readonly Sizes[]): Sizes => all.reduce((a, b) => ({ asked: a.asked + b.asked, files: a.files + b.files, thought: a.thought + b.thought, said: a.said + b.said, tools: a.tools + b.tools, unread: a.unread + b.unread }), none())
const chars = (s: Sizes) => s.asked + s.files + s.thought + s.said + s.tools

/** Characters in a token as this chat's replies had them. */
export function perToken(messages: readonly Message[]): number {
  let wrote = 0, tokens = 0, open = 0
  for (const m of messages) {
    if (m.role === "user") open = 0
    if (m.role !== "assistant") continue
    open += m.content.length + (m.reasoning_content?.length ?? 0) + (m.tool_calls ?? []).reduce((n, c) => n + c.function.arguments.length, 0) + argsIn(m.meta?.steps)
    if (m.meta?.tokens) { wrote += open; tokens += m.meta.tokens; open = 0 }
  }
  return tokens > 200 ? Math.min(6, Math.max(1.5, wrote / tokens)) : USUAL
}

export const liveChars = (l: Live | null): number => (l ? l.content.length + l.reasoning.length + resultsIn(l.steps) + argsIn(l.steps) : 0)

/** The tokens that the next request has before its reply. `head`: what stands before the first message; `live`: characters of the reply on its way. */
export function usedOf(messages: readonly Message[], live: number, head: number): number {
  const at = messages.findLastIndex((m) => m.meta?.context), per = perToken(messages)
  return Math.round((at < 0 ? head : messages[at].meta!.context!) + (chars(sum(messages.slice(at + 1).map(sizeOf))) + live) / per)
}

const NOTES = /^(notes|preferences)\b/
/** The same, part by part, the largest groups in the order they are read. They add up to `total`. `view`: how the server folded it (Infinity). */
export function partsOf({ messages, live, blocks, page, total, view }: { messages: readonly Message[]; live: Live | null; blocks: readonly Block[]; /** Tokens of this page's own words and tools. */ page: number; total: number; view?: ContextView }): Part[] {
  const notes = blocks.filter((b) => NOTES.test(b.name)).reduce((n, b) => n + b.tokens, 0), rules = blocks.reduce((n, b) => n + b.tokens, 0) - notes + page
  const head: Part[] = [{ id: "rules", name: "Instructions and tools", tokens: rules, color: "var(--p4)" }, { id: "notes", name: "Notes and preferences", tokens: notes, color: "var(--p5)" }]
  const per = perToken(messages), all = sum(messages.map(sizeOf)), at = (n: number) => n / per
  const talk: Part[] = view
    ? [...LANES].reverse().map((l) => ({ id: l.id, name: l.name, tokens: view.used[l.id], color: l.color }))
    : [
        { id: "asked", name: "Your messages", tokens: at(all.asked), color: "var(--p0)" },
        { id: "files", name: "Files", tokens: at(all.files), color: "var(--p2)" },
        { id: "thought", name: "Thinking", tokens: at(all.thought + (live?.reasoning.length ?? 0)), color: "var(--ember)" },
        { id: "said", name: "Replies", tokens: at(all.said + (live?.content.length ?? 0)), color: "var(--p1)" },
        { id: "tools", name: "Tool calls and results", tokens: at(all.tools + resultsIn(live?.steps) + argsIn(live?.steps)), color: "var(--p3)" },
      ]
  const fixed = Math.min(total, rules + notes), worked = talk.reduce((n, p) => n + p.tokens, 0), left = total - fixed - worked
  // more than there is: the estimates give way, in proportion; less: the files that only the server can read, else the marks around the messages
  const scaled = left < 0 && worked > 0 ? talk.map((p) => ({ ...p, tokens: (p.tokens * (total - fixed)) / worked })) : talk
  const rest = Math.max(0, left), parts = [...head, ...scaled]
  if (rest > 0 && !view && all.unread) parts.find((p) => p.id === "files")!.tokens += rest
  else if (rest > 0.01 * total) parts.push({ id: "rest", name: "Everything else", tokens: rest, color: "var(--fg-3)" })
  return parts.map((p) => ({ ...p, tokens: Math.round(p.tokens) })).filter((p) => p.tokens > 0)
}
