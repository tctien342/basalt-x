/** One short streamed reply for "Try it": thinking off, at most 1024 tokens. */
import { api } from "@/api/client"

export type Message = { role: "user" | "assistant"; content: string }
export interface Reply { text: string; thinking: string }

export async function streamReply(model: string, messages: Message[], temperature: number, signal: AbortSignal, onText: (r: Reply) => void): Promise<Reply> {
  const stream = await api.chat.stream({ model, messages, temperature, max_tokens: 1024, reasoning_effort: "none" }, signal)
  const reply = { text: "", thinking: "" }
  for await (const event of stream.read()) {
    let data: { error?: { message?: string }; choices?: { delta?: Record<string, string | undefined> }[] }
    try { data = JSON.parse(event.data) } catch { continue }
    if (data.error) throw new Error(data.error.message || "The reply stopped with an error.")
    const delta = data.choices?.[0]?.delta
    if (!delta) continue
    reply.text += delta.content ?? ""
    reply.thinking += delta.reasoning_content ?? delta.reasoning ?? ""
    onText({ ...reply })
  }
  if (!reply.text && !reply.thinking) throw new Error("The model answered with nothing. Try the prompt again.")
  return reply
}
