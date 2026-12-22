// The bridge transport: the one place the console speaks the engine's
// OpenAI-compatible wire (POST /v1/chat/completions, SSE) and the AI SDK's
// UIMessageChunk stream. Everything above it (useChat, the store, the orb, the
// Chat tab) is transport-agnostic — port of the request half of
// serve/web/chat.js `stream()`.
import type { ChatTransport, UIMessage, UIMessageChunk } from "ai"

import { getSessionKey } from "@/lib/storage"

import { LOCKED, ensureModels, preloadFindSkills, settingsForRequest, systemText } from "./chatStore"
import { errText, toolContent, toolWire } from "./tools"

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
    errorText: p.errorText,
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

/* ---- SSE -> UIMessageChunk (vanilla eat()) ---- */

interface PartialCall {
  id: string
  name: string
  args: string
  started: boolean
}

function chunkStream(body: ReadableStream<Uint8Array> | null): ReadableStream<UIMessageChunk> {
  const reader = body?.getReader()
  const decoder = new TextDecoder()
  const calls = new Map<number, PartialCall>()
  let buf = ""

  return new ReadableStream<UIMessageChunk>({
    async start(controller) {
      let closed = false
      const emit = (chunk: UIMessageChunk) => {
        if (!closed) controller.enqueue(chunk)
      }
      let textOpen = false
      let reasoningOpen = false
      const finishCalls = () => {
        for (const [index, c] of calls) {
          const id = c.id || "call_" + index
          let input: unknown = {}
          try {
            input = c.args.trim() ? JSON.parse(c.args) : {}
          } catch {
            input = {}
          }
          emit({ type: "tool-input-available", toolCallId: id, toolName: c.name, input })
        }
        calls.clear()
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
        if (j.error) {
          emit({ type: "error", errorText: errText(j.error) || "stream error" })
          return
        }
        const ch = j.choices?.[0]
        if (!ch) return
        const x = (ch.delta ?? {}) as { content?: unknown; reasoning_content?: unknown; reasoning?: unknown; tool_calls?: Array<Record<string, unknown>> }
        const rs = typeof x.reasoning_content === "string" ? x.reasoning_content : typeof x.reasoning === "string" ? x.reasoning : ""
        if (rs) {
          if (!reasoningOpen) {
            reasoningOpen = true
            emit({ type: "reasoning-start", id: "reasoning-0" })
          }
          emit({ type: "reasoning-delta", id: "reasoning-0", text: rs })
        }
        const content = typeof x.content === "string" ? x.content : ""
        if (content) {
          if (!textOpen) {
            textOpen = true
            emit({ type: "text-start", id: "text-0" })
          }
          emit({ type: "text-delta", id: "text-0", text: content })
        }
        for (const tc of (x.tool_calls ?? []) as Array<{ index?: number; id?: string; function?: { name?: string; arguments?: string } }>) {
          const index = tc.index ?? 0
          const c = calls.get(index) ?? { id: "", name: "", args: "", started: false }
          calls.set(index, c)
          if (tc.id) c.id = tc.id
          if (tc.function?.name) c.name = tc.function.name
          if (tc.function?.arguments) c.args += tc.function.arguments
          const id = c.id || "call_" + index
          if (!c.started && c.name) {
            c.started = true
            emit({ type: "tool-input-start", toolCallId: id, toolName: c.name })
          }
          if (tc.function?.arguments) emit({ type: "tool-input-delta", toolCallId: id, inputTextDelta: tc.function.arguments })
        }
        if (ch.finish_reason) {
          finishCalls()
          const reason =
            ch.finish_reason === "tool_calls" ? "tool-calls" : ch.finish_reason === "length" ? "length" : ch.finish_reason === "content_filter" ? "content-filter" : "stop"
          emit({ type: "finish", finishReason: reason })
        }
      }

      controller.enqueue({ type: "start" })
      try {
        if (reader) {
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
      } finally {
        closed = true
        if (calls.size) finishCalls() // a stream that ends without a finish_reason still answers its calls
        controller.close()
      }
    },
  })
}

/* ---- the transport ---- */

export class BridgeChatTransport implements ChatTransport<UIMessage> {
  sendMessages({ messages, abortSignal }: Parameters<ChatTransport<UIMessage>["sendMessages"]>[0]): Promise<ReadableStream<UIMessageChunk>> {
    return this.request(messages, abortSignal)
  }

  private async request(messages: UIMessage[], signal: AbortSignal | undefined): Promise<ReadableStream<UIMessageChunk>> {
    // the first request of a page checks the stored model against what is
    // served, and the chat's default skill loads before the first round
    if (!signal?.aborted) await Promise.all([ensureModels(), preloadFindSkills()])
    const s = settingsForRequest()
    const body: Record<string, unknown> = {
      ...(s.model ? { model: s.model } : {}),
      stream: true,
      tools: toolWire(),
      tool_choice: "auto",
      temperature: s.temp,
      reasoning_effort: s.effort,
      messages: [{ role: "system", content: systemText() }, ...wireMessages(messages)],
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
    return chunkStream(r.body)
  }
}
