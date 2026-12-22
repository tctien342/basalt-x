// The one chat store: a single AI SDK `Chat` instance that the Chat tab and
// the orb both bind (DESIGN.md §3 — "both bind one useChat store"), plus its
// persisted conversation (`basalt.chat.v1`, ≈200 msgs) and the pure
// derivations the orb and status line read. Port of serve/web/chat.js
// state (st/load/save/tidy). Settings, the model check, the skill preload and
// the status line live in chatSettings.ts (the transport reads those too).
import { Chat } from "@ai-sdk/react"
import { generateId, type UIMessage } from "ai"

import { getChat, setChat, type ChatV1Message } from "@/lib/storage"

import { BridgeChatTransport, toolCallOf, toolCallsOf } from "./bridgeTransport"
import { MAX_MSGS, MAX_ROUNDS, applyStoredSettings, setChatStatus, setSettingsPersister, settingsForRequest } from "./chatSettings"
import type { OrbStateInput } from "./orbState"
import { approvalCount, clearApprovals } from "./tools"

export {
  DEFAULT_TEMP,
  EFFORTS,
  LOCKED,
  MAX_MSGS,
  MAX_ROUNDS,
  SYSTEM,
  getChatSettings,
  getChatStatus,
  resetChatInternals,
  setChatEffort,
  setChatModel,
  setChatTemp,
  subscribeChatSettings,
  subscribeChatStatus,
  type ChatSettings,
  type ChatSettingsView,
  type Effort,
} from "./chatSettings"

/* ---- conversation: load, repair (tidy), cap, persist ---- */

type RawMessage = Record<string, unknown>

const isRaw = (m: unknown): m is RawMessage => !!m && typeof m === "object" && !Array.isArray(m)

/**
 * One stored message (either the vanilla wire shape or a persisted UIMessage)
 * into a UIMessage. Vanilla `tool` messages fold into the assistant message
 * above them as tool outputs; `system` is dropped (the transport adds it).
 */
function toUIMessage(m: RawMessage): UIMessage | null {
  const role = typeof m.role === "string" ? m.role : ""
  if (!role || role === "system") return null
  const id = typeof m.id === "string" && m.id ? m.id : generateId()
  if (Array.isArray(m.parts)) {
    return { id, role: role as UIMessage["role"], parts: m.parts as UIMessage["parts"] }
  }
  const content = typeof m.content === "string" ? m.content : ""
  if (role === "user") {
    return { id, role: "user", parts: [{ type: "text", text: content }] }
  }
  if (role === "assistant") {
    const parts: unknown[] = []
    if (content) parts.push({ type: "text", text: content })
    const reasoning = typeof m.reasoning_content === "string" ? m.reasoning_content : ""
    if (reasoning) parts.push({ type: "reasoning", text: reasoning })
    const calls = Array.isArray(m.tool_calls) ? m.tool_calls : []
    for (const c of calls) {
      if (!isRaw(c)) continue
      const fn = isRaw(c.function) ? c.function : {}
      let input: unknown = {}
      try {
        input = typeof fn.arguments === "string" && fn.arguments.trim() ? JSON.parse(fn.arguments) : {}
      } catch {
        input = {}
      }
      parts.push({
        type: `tool-${typeof fn.name === "string" ? fn.name : "tool"}`,
        toolCallId: typeof c.id === "string" ? c.id : generateId(),
        state: "input-available",
        input,
      })
    }
    return { id, role: "assistant", parts: parts as UIMessage["parts"] }
  }
  if (role === "tool") {
    // folded into the last assistant message by foldToolResults below
    return {
      id,
      role: "assistant",
      parts: [{ type: "__tool_result__", toolCallId: m.tool_call_id, content }] as unknown as UIMessage["parts"],
    }
  }
  return null
}

/** Vanilla `tool` messages become outputs of the tool call they answer. */
function foldToolResults(messages: UIMessage[]): UIMessage[] {
  const out: UIMessage[] = []
  for (const m of messages) {
    const results = m.role === "assistant" ? m.parts.filter((p) => (p as { type?: string }).type === "__tool_result__") : []
    if (!results.length) {
      out.push(m)
      continue
    }
    for (const m2 of out.reverse()) {
      if (m2.role === "assistant") {
        m2.parts = m2.parts.map((p) => {
          const res = results.find((r) => (r as { toolCallId?: unknown }).toolCallId === (p as { toolCallId?: unknown }).toolCallId)
          if (!res) return p
          let output: unknown = (res as { content?: unknown }).content
          try {
            output = JSON.parse(String(output))
          } catch {
            /* not JSON */
          }
          return { ...p, state: "output-available", output }
        }) as UIMessage["parts"]
        break
      }
    }
  }
  return out.filter((m) => m.parts.some((p) => (p as { type?: string }).type !== "__tool_result__"))
}

/** A transcript must start at a user turn and answer every tool call (vanilla tidy). */
function tidy(messages: UIMessage[]): UIMessage[] {
  let i = 0
  while (i < messages.length && messages[i].role !== "user") i++
  const out: UIMessage[] = []
  for (const m of messages.slice(i)) {
    if (m.role !== "assistant") {
      out.push(m)
      continue
    }
    const calls = toolCallsOf(m)
    if (!calls.length) {
      out.push(m)
      continue
    }
    const answered = new Set(calls.filter((c) => c.state === "output-available" || c.state === "output-error").map((c) => c.toolCallId))
    const parts = m.parts.map((p) => {
      const c = toolCallOf(p)
      if (c && !answered.has(c.toolCallId)) return { ...p, state: "output-available", output: { error: "interrupted" } }
      return p
    })
    out.push({ ...m, parts: parts as UIMessage["parts"] })
  }
  return out
}

export function loadStoredChat(): UIMessage[] {
  const stored = getChat()
  if (!stored) return []
  applyStoredSettings(stored.model, stored.effort, stored.temp)
  const raw = (stored.messages ?? []).filter(isRaw).map(toUIMessage).filter((m): m is UIMessage => m !== null)
  return tidy(foldToolResults(raw))
}

function persist(messages?: UIMessage[]): void {
  const s = settingsForRequest()
  const msgs = messages ?? currentChat?.messages ?? []
  let out = msgs
  if (out.length > MAX_MSGS) out = tidy(out.slice(-MAX_MSGS))
  setChat({ model: s.model, effort: s.effort, temp: s.temp, messages: out as unknown as ChatV1Message[] })
}

/* ---- the shared chat (orb and Chat tab bind this one instance) ---- */

let currentChat: Chat<UIMessage> | null = null

export function createChat(): Chat<UIMessage> {
  const instance: Chat<UIMessage> = new Chat<UIMessage>({
    id: "basalt-javis-chat",
    messages: loadStoredChat(),
    transport: new BridgeChatTransport(),
    // the transport runs the round loop itself (vanilla turn semantics); the
    // SDK never resubmits on its own
    sendAutomaticallyWhen: () => false,
  })
  currentChat = instance
  return instance
}

/** The app's one chat instance. */
export const chat: Chat<UIMessage> = createChat()

// Settings persist with the conversation (one basalt.chat.v1 write).
setSettingsPersister(() => persist())
// Persist on every settled change (the throttle keeps a streaming turn from
// writing localStorage per token; the cap + tidy run inside persist()).
chat["~registerMessagesCallback"]?.(() => persist(), 50)

/* ---- stop / new chat ---- */

export async function stopChat(): Promise<void> {
  clearApprovals()
  setChatStatus("Stopped.")
  await chat.stop()
}

export function newChat(): void {
  clearApprovals()
  void chat.stop()
  chat.messages = []
  persist([])
  setChatStatus("")
}

/** The round-cap status the vanilla console shows after MAX_ROUNDS rounds. */
export function roundCapHit(messages: UIMessage[]): boolean {
  let lastUser = -1
  messages.forEach((m, i) => {
    if (m.role === "user") lastUser = i
  })
  const withCalls = messages.slice(lastUser + 1).filter((m) => toolCallsOf(m).length > 0)
  if (withCalls.length < MAX_ROUNDS) return false
  const last = withCalls[withCalls.length - 1]
  return toolCallsOf(last).every((c) => c.state === "output-available" || c.state === "output-error")
}

/* ---- orb derivation (pure inputs for orbState) ---- */

export interface OrbChatSnapshot {
  status: string
  messages: UIMessage[]
  error: Error | undefined
}

/** Which phase the in-flight turn is in: the last assistant message's parts decide. */
export function phaseOf(messages: UIMessage[]): "wait" | "think" | "tool" | "answer" {
  for (let i = messages.length - 1; i >= 0; i--) {
    const m = messages[i]
    if (m.role !== "assistant") continue
    const calls = toolCallsOf(m)
    if (calls.some((c) => c.state !== "output-available" && c.state !== "output-error")) return "tool"
    if (m.parts.some((p) => p.type === "text" && p.text)) return "answer"
    if (m.parts.some((p) => p.type === "reasoning" && p.text)) return "think"
    return "wait"
  }
  return "wait"
}

export function orbInput(snapshot: OrbChatSnapshot, open: boolean): OrbStateInput {
  const last = snapshot.messages[snapshot.messages.length - 1]
  const pendingTool = last ? toolCallsOf(last).some((c) => c.state !== "output-available" && c.state !== "output-error") : false
  const busy = snapshot.status === "submitted" || snapshot.status === "streaming" || pendingTool
  return {
    busy,
    phase: busy ? phaseOf(snapshot.messages) : null,
    approvals: approvalCount(),
    error: snapshot.error !== undefined,
    open,
  }
}
