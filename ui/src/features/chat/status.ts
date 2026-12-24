// What the chat is doing, for the round button on other pages. Kept apart so the button loads without the chat.
/** What the reply on its way is at: the engine reads, thinks or writes, or a tool is at work. */
export type Phase = "reading" | "thinking" | "writing" | "tool"
export interface Status { working: boolean; approval: boolean; failed: boolean; phase: Phase; /** A reply came while nobody looked. */ done: boolean }

export type OrbState = "idle" | "listening" | Phase | "approval" | "done" | "failed"
/** The one state the orb shows. Approval wins: the model is waiting for the user. */
export const orbState = (s: Status): OrbState => (s.approval ? "approval" : s.working ? s.phase : s.failed ? "failed" : s.done ? "done" : "idle")
/** The state as a word, said beside the picture. */
export const ORB_WORDS: Record<OrbState, string> = {
  idle: "Ready", listening: "Ready", reading: "Reading", thinking: "Thinking", writing: "Writing", tool: "At work", approval: "Waiting for you", done: "Reply ready", failed: "Failed",
}

/** Opens the quick chat from a page; the number tells one press from the next. */
let presses = 0
const pressed = new Set<() => void>()
export const quickChat = {
  get: () => presses,
  subscribe(f: () => void) { pressed.add(f); return () => { pressed.delete(f) } },
  open() { presses++; for (const f of pressed) f() },
}

let status: Status = { working: false, approval: false, failed: false, phase: "reading", done: false }
let viewers = 0
const subscribers = new Set<() => void>()

export const chatStatus = {
  get: () => status,
  subscribe(f: () => void) {
    subscribers.add(f)
    return () => { subscribers.delete(f) }
  },
  set(patch: Partial<Status>) {
    const next = { ...status, ...patch }
    if (viewers > 0) next.failed = next.done = false      // what the user is looking at needs no badge
    if ((Object.keys(next) as (keyof Status)[]).every((k) => next[k] === status[k])) return
    status = next
    for (const f of subscribers) f()
  },
  /** While a view of the conversation is mounted. */
  watch() {
    viewers++
    chatStatus.set({})
    return () => { viewers-- }
  },
}
