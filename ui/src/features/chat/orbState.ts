// The orb's state machine — a pure function of what the chat is doing
// (port of serve/web/chat.js `orbState`; tests port serve/tests/test_web_orb.cjs).
// Approval wins over everything (the model is waiting for the user); a request in
// flight is "streaming" once answer tokens arrive and "thinking" before that
// (waiting, reasoning or running a tool); a failed request shows "error" until
// the panel is opened (DESIGN.md §8 orb state machine).
import type { StringKey } from "@/lib/strings"

export type OrbState = "idle" | "thinking" | "streaming" | "approval" | "error"

/** What the in-flight request is doing: wait → think → tool → answer. */
export type ChatPhase = "wait" | "think" | "tool" | "answer"

export interface OrbStateInput {
  /** A request is in flight (submitted or streaming). */
  busy: boolean
  /** The current round's phase; null when nothing is in flight. */
  phase: ChatPhase | null
  /** Tool calls waiting for the user's Approve/Reject decision. */
  approvals: number
  /** The last request failed and the failure has not been seen. */
  error: boolean
  /** The chat panel is open. */
  open: boolean
}

export function orbState(input: OrbStateInput): OrbState {
  const { busy, phase, approvals, error, open } = input
  if (approvals > 0) return "approval"
  if (busy) return phase === "answer" ? "streaming" : "thinking"
  return error && !open ? "error" : "idle"
}

/** The accessible name per state (vanilla ORB_NAMES) — every state has its own. */
export const ORB_NAME_KEYS: Record<OrbState, StringKey> = {
  idle: "orb.name.idle",
  thinking: "orb.name.thinking",
  streaming: "orb.name.streaming",
  approval: "orb.name.approval",
  error: "orb.name.error",
}

/** The orb's title hint: the accessible name with the "Open chat" lead-in swapped (vanilla sync()). */
export function orbTitle(name: string): string {
  return name.replace("Open chat", "Chat")
}
