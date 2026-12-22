// What the chat is doing, for the round button on other pages. Kept apart so the button loads without the chat.
export interface Status { working: boolean; approval: boolean; failed: boolean }

export type OrbState = "idle" | "working" | "approval" | "failed"
/** The one state the round button shows. Approval wins: the model is waiting for the user. */
export const orbState = (s: Status): OrbState => (s.approval ? "approval" : s.working ? "working" : s.failed ? "failed" : "idle")

let status: Status = { working: false, approval: false, failed: false }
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
    if (viewers > 0) next.failed = false      // a failure the user is looking at needs no badge
    if (next.working === status.working && next.approval === status.approval && next.failed === status.failed) return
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
