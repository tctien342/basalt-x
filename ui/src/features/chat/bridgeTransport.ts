// The bridge transport: the one place the console speaks the engine's
// OpenAI-compatible wire (POST /v1/chat/completions, SSE) and the AI SDK's
// UIMessageChunk stream. Port of the request half of serve/web/chat.js
// `stream()` + `turn()`: ONE user turn = ONE stream = up to MAX_ROUNDS rounds
// (the transport runs the tool loop itself and answers every call), exactly
// like the vanilla console — the SDK resubmit loop is not the driver here.
import type { ChatTransport, UIMessage, UIMessageChunk } from "ai"

import { getSessionKey } from "@/lib/storage"
import { t } from "@/lib/strings"

import { LOCKED, MAX_ROUNDS, ensureModels, preloadFindSkills, setChatStatus, settingsForRequest, systemText } from "./chatSettings"
import { errText, runTool, toolContent, toolWire } from "./tools"

/* ---- UIMessage[] -> the OpenAI wire messages (vanilla stream() body) ---- */

interface WireMessage {
  role: "system" | "user" | "assistant" | "tool"
  content: string
  reasoning_content?: string
  tool_calls?: Array<{ id: string; type: "function"; function: { name: string; arguments: string } }>
  tool_call_id?: string
}

export interface ToolCallView {
  toolCallId: string
  toolName: string
  state: string
  input: unknown
  output?: unknown
  errorText?: string
}

/** A tool invocation part of a UIMessage (dynamic or named `tool-*`). */
export function toolCallOf(part: unknown): ToolCallView | null {
  if (!part || typeof part !== "object") return null
  const p = part as { type?: unknown; toolCallId?: unknown; toolName?: unknown; state?: unknown; input?: unknown; output?: unknown; errorText?: unknown }
  if (typeof p.type !== "string" || !(p.type === "dynamic-tool" || p.type.startsWith("tool-"))) return null
  return {
    toolCallId: String(p.toolCallId ?? ""),
    toolName: String(p.toolName ?? ""),
    state: String(p.state ?? ""),
    input: p.input,
    output: p.output,
    errorText: typeof p.errorText === "string" ? p.errorText : undefined,
  }
}

export function toolCallsOf(message: UIMessage): ToolCallView[] {
  if (message.role !== "assistant") return []
  return message.parts.map(toolCallOf).filter((c): c is ToolCallView => c !== null)
}

const textOf = (message: UIMessage): string =>
  message.parts
    .map((p) => (p.type === "text" ? p.text : ""))
    .join("")

const reasoningOf = (message: UIMessage): string =>
  message.parts
    .map((p) => (p.type === "reasoning" ? p.text : ""))
    .join("")

function wireMessages(messages: UIMessage[]): WireMessage[] {
  const out: WireMessage[] = []
  for (const m of messages) {
    if (m.role === "user") {
      out.push({ role: "user", content: textOf(m) })
      continue
    }
    if (m.role !== "assistant") continue // system is prepended by the caller
    const msg: WireMessage = { role: "assistant", content: textOf(m) }
    const reasoning = reasoningOf(m)
    if (reasoning) msg.reasoning_content = reasoning
    const calls = toolCallsOf(m)
    if (calls.length) {
      msg.tool_calls = calls.map((c) => ({
        id: c.toolCallId,
        type: "function" as const,
        function: { name: c.toolName, arguments: JSON.stringify(c.input ?? {}) },
      }))
    }
    out.push(msg)
    // every tool call the message answers becomes a tool message (vanilla order)
    for (const c of calls) {
      if (c.state === "output-available") out.push({ role: "tool", tool_call_id: c.toolCallId, content: toolContent(c.output) })
      else if (c.state === "output-error") out.push({ role: "tool", tool_call_id: c.toolCallId, content: toolContent({ error: c.errorText }) })
    }
  }
  return out
}

/* ---- one SSE round: chunks out, the round's collected result back ---- */

interface RoundCall {
  id: string
  name: string
  input: unknown
}
interface RoundResult {
  content: string
  reasoning: string
  calls: RoundCall[]
  finish: string | null
}

interface PartialCall {
  id: string
  name: string
  args: string
  started: boolean
}

async function streamRound(
  wire: WireMessage[],
  signal: AbortSignal | undefined,
  emit: (chunk: UIMessageChunk) => void,
): Promise<RoundResult> {
  const s = settingsForRequest()
  const body: Record<string, unknown> = {
    ...(s.model ? { model: s.model } : {}),
    stream: true,
    tools: toolWire(),
    tool_choice: "auto",
    temperature: s.temp,
    reasoning_effort: s.effort,
    messages: [{ role: "system", content: systemText() }, ...wire],
  }
  const headers: Record<string, string> = { "Content-Type": "application/json" }
  const key = getSessionKey()
  if (key) headers.Authorization = "Bearer " + key
  const r = await fetch("/v1/chat/completions", { method: "POST", headers, body: JSON.stringify(body), signal })
  if (!r.ok) {
    let d: unknown = null
    try {
      d = await r.json()
    } catch {
      /* no JSON body */
    }
    throw new Error(r.status === 401 ? LOCKED : errText(d) || "HTTP " + r.status)
  }

  const result: RoundResult = { content: "", reasoning: "", calls: [], finish: null }
  const partials = new Map<number, PartialCall>()
  let textOpen = false
  let reasoningOpen = false
  const closeText = () => {
    if (textOpen) {
      textOpen = false
      emit({ type: "text-end", id: "text-0" })
    }
  }
  const closeReasoning = () => {
    if (reasoningOpen) {
      reasoningOpen = false
      emit({ type: "reasoning-end", id: "reasoning-0" })
    }
  }

  const eat = (line: string) => {
    if (!line.startsWith("data:")) return
    const d = line.slice(5).trim()
    if (!d || d === "[DONE]") return
    let j: { error?: unknown; choices?: Array<{ delta?: Record<string, unknown>; finish_reason?: string | null }> }
    try {
      j = JSON.parse(d)
    } catch {
      return
    }
    if (j.error) throw new Error(errText(j.error) || "stream error")
    const ch = j.choices?.[0]
    if (!ch) return
    const x = (ch.delta ?? {}) as {
      content?: unknown
      reasoning_content?: unknown
      reasoning?: unknown
      tool_calls?: Array<{ index?: number; id?: string; function?: { name?: string; arguments?: string } }>
    }
    const rs = typeof x.reasoning_content === "string" ? x.reasoning_content : typeof x.reasoning === "string" ? x.reasoning : ""
    if (rs) {
      closeText() // reasoning and answer never interleave inside one part
      if (!reasoningOpen) {
        reasoningOpen = true
        emit({ type: "reasoning-start", id: "reasoning-0" })
      }
      emit({ type: "reasoning-delta", id: "reasoning-0", delta: rs })
      result.reasoning += rs
    }
    const content = typeof x.content === "string" ? x.content : ""
    if (content) {
      closeReasoning()
      if (!textOpen) {
        textOpen = true
        emit({ type: "text-start", id: "text-0" })
      }
      emit({ type: "text-delta", id: "text-0", delta: content })
      result.content += content
    }
    for (const tc of x.tool_calls ?? []) {
      const index = tc.index ?? 0
      const c = partials.get(index) ?? { id: "", name: "", args: "", started: false }
      partials.set(index, c)
      if (tc.id) c.id = tc.id
      if (tc.function?.name) c.name = tc.function.name
      if (tc.function?.arguments) c.args += tc.function.arguments
      const id = c.id || "call_" + index
      if (!c.started && c.name) {
        closeText()
        closeReasoning()
        c.started = true
        emit({ type: "tool-input-start", toolCallId: id, toolName: c.name })
      }
      if (tc.function?.arguments) emit({ type: "tool-input-delta", toolCallId: id, inputTextDelta: tc.function.arguments })
    }
    if (ch.finish_reason) {
      result.finish = ch.finish_reason
      for (const [index, c] of partials) {
        const id = c.id || "call_" + index
        let input: unknown = {}
        try {
          input = c.args.trim() ? JSON.parse(c.args) : {}
        } catch {
          input = {}
        }
        result.calls.push({ id, name: c.name, input })
        emit({ type: "tool-input-available", toolCallId: id, toolName: c.name, input })
      }
      partials.clear()
      closeText()
      closeReasoning()
    }
  }

  const reader = r.body?.getReader()
  if (reader) {
    const decoder = new TextDecoder()
    let buf = ""
    for (;;) {
      const { done, value } = await reader.read()
      if (done) break
      buf += decoder.decode(value, { stream: true })
      for (let i = buf.indexOf("\n"); i >= 0; i = buf.indexOf("\n")) {
        eat(buf.slice(0, i).replace(/\r$/, ""))
        buf = buf.slice(i + 1)
      }
    }
    eat(buf.trim())
  }
  // a stream that ends without a finish_reason still answers its calls
  for (const [index, c] of partials) {
    const id = c.id || "call_" + index
    let input: unknown = {}
    try {
      input = c.args.trim() ? JSON.parse(c.args) : {}
    } catch {
      input = {}
    }
    result.calls.push({ id, name: c.name, input })
    emit({ type: "tool-input-available", toolCallId: id, toolName: c.name, input })
  }
  closeText()
  closeReasoning()
  return result
}

/* ---- the transport ---- */

let messageSeq = 0

export class BridgeChatTransport implements ChatTransport<UIMessage> {
  sendMessages({ messages, abortSignal }: Parameters<ChatTransport<UIMessage>["sendMessages"]>[0]): Promise<ReadableStream<UIMessageChunk>> {
    return this.request(messages, abortSignal)
  }

  /** The bridge has no resumable streams: a reconnect finds nothing. */
  reconnectToStream(): Promise<ReadableStream<UIMessageChunk> | null> {
    return Promise.resolve(null)
  }

  private async request(messages: UIMessage[], signal: AbortSignal | undefined): Promise<ReadableStream<UIMessageChunk>> {
    return new ReadableStream<UIMessageChunk>({
      async start(controller) {
        let closed = false
        const emit = (chunk: UIMessageChunk) => {
          if (!closed) controller.enqueue(chunk)
        }
        try {
          // the first request of a page checks the stored model against what is
          // served, and the chat's default skill loads before the first round
          if (!signal?.aborted) await Promise.all([ensureModels(), preloadFindSkills()])
          emit({ type: "start", messageId: "msg-" + ++messageSeq })
          const wire = wireMessages(messages)
          let rounds = 0
          for (;;) {
            rounds++
            const round = await streamRound(wire, signal, emit)
            const wantsTools = round.finish === "tool_calls" && round.calls.length > 0
            if (!wantsTools) {
              emit({ type: "finish", finishReason: "stop" })
              break
            }
            // the round's assistant message + every tool answer join the wire
            const assistant: WireMessage = { role: "assistant", content: round.content }
            if (round.reasoning) assistant.reasoning_content = round.reasoning
            assistant.tool_calls = round.calls.map((c) => ({ id: c.id, type: "function" as const, function: { name: c.name, arguments: JSON.stringify(c.input) } }))
            wire.push(assistant)
            for (const c of round.calls) {
              const output = await runTool(c.name, c.input, c.id)
              emit({ type: "tool-output-available", toolCallId: c.id, output })
              wire.push({ role: "tool", tool_call_id: c.id, content: toolContent(output) })
            }
            // vanilla: the 12th round still answers its calls, then the turn
            // stops with the "send a message to go on" status
            if (rounds >= MAX_ROUNDS) {
              emit({ type: "finish", finishReason: "tool-calls" })
              setChatStatus(t("chat.roundsCap", { n: MAX_ROUNDS }))
              break
            }
          }
        } catch (e) {
          // a failed request reaches the chat as an error chunk (the status line
          // shows it); an explicit Stop is not an error (vanilla: "Stopped.")
          if (!(e instanceof Error && e.name === "AbortError")) emit({ type: "error", errorText: e instanceof Error ? e.message : String(e) })
        } finally {
          closed = true
          controller.close()
        }
      },
    })
  }
}
