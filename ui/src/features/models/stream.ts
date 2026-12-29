/** One short streamed reply for "Try it": thinking off, at most 1024 tokens. */
import { api } from "@/api/client"
import { paced } from "@/lib/paced"

export type Message = { role: "user" | "assistant"; content: string }
export interface Reply { text: string; thinking: string }
export interface Figures { tokens: number; /** Tokens a second while it wrote; 0 when the server sent none. */ speed: number }

export async function streamReply(model: string, messages: Message[], temperature: number, signal: AbortSignal, onText: (r: Reply) => void, more: Record<string, unknown> = {}): Promise<Reply & { figures?: Figures }> {
  const stream = await api.chat.stream({ model, messages, temperature, max_tokens: 1024, reasoning_effort: "none", stream_options: { include_usage: true }, ...more }, signal)
  const reply = { text: "", thinking: "" }
  let figures: Figures | undefined
  // a fast reply comes token by token; twenty pictures a second are enough to read along
  const drawn = paced(() => onText({ ...reply }), 50)
  try {
    for await (const event of stream.read()) {
      let data: { usage?: { completion_tokens?: number } | null; timings?: { predicted_per_second?: number } | null; error?: { message?: string }; choices?: { delta?: Record<string, string | undefined> }[] }
      try { data = JSON.parse(event.data) } catch { continue }
      if (data.error) throw new Error(data.error.message || "The reply stopped with an error.")
      if (data.usage || data.timings) figures = { tokens: data.usage?.completion_tokens ?? figures?.tokens ?? 0, speed: data.timings?.predicted_per_second ?? figures?.speed ?? 0 }
      const delta = data.choices?.[0]?.delta
      if (!delta) continue
      reply.text += delta.content ?? ""
      reply.thinking += delta.reasoning_content ?? delta.reasoning ?? ""
      drawn.ask()
    }
  } finally {
    drawn.flush()
  }
  if (!reply.text && !reply.thinking) throw new Error("The model answered with nothing. Try the prompt again.")
  return figures ? { ...reply, figures } : reply
}
