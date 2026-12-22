// The conversation renderer (port of serve/web/chat.js render/toolView):
// user text, assistant reasoning + markdown + tool calls, all as text/DOM —
// no element is ever made from model text except through md.ts. Tool blocks
// carry the Approve card (while waiting) and the Undo/alias cards (after).
import { useSyncExternalStore } from "react"
import { IconArrowRight } from "@tabler/icons-react"

import { Bubble, BubbleContent } from "@/components/ui/bubble"
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible"
import { Message, MessageContent } from "@/components/ui/message"
import { t } from "@/lib/strings"

import { MarkdownView } from "./MarkdownView"
import { AliasCard, ApproveCard, NoteUndoCard } from "./ToolCards"
import { subscribeApprovals, pendingApprovals, type PendingApproval } from "./tools"
import { toolCallOf, type ToolCallView } from "./bridgeTransport"
import type { UIMessage } from "ai"

const isObj = (v: unknown): v is Record<string, unknown> => !!v && typeof v === "object" && !Array.isArray(v)

function userText(m: UIMessage): string {
  return m.parts.map((p) => (p.type === "text" ? p.text : "")).join("")
}

function UserMessage({ text }: { text: string }) {
  return (
    <Message align="end" data-slot="chat-user">
      <MessageContent>
        <Bubble align="end" variant="secondary" className="chat-user-bubble">
          <BubbleContent className="whitespace-pre-wrap">{text}</BubbleContent>
        </Bubble>
      </MessageContent>
    </Message>
  )
}

/** One tool call: the Approve card while it waits, the result trace after. */
function ToolBlock({ call, approvals }: { call: ToolCallView; approvals: PendingApproval[] }) {
  const pending = approvals.find((a) => a.toolCallId === call.toolCallId)
  const args = call.input === undefined ? "" : JSON.stringify(call.input)
  const result = call.state === "output-available" ? call.output : call.state === "output-error" ? { error: call.errorText } : undefined
  const out = isObj(result) ? result : undefined
  const noteBatch = call.toolName.startsWith("note_") && out && typeof out.batch === "string"
  const alias =
    out && out.ok === true && (call.toolName === "create_alias" || call.toolName === "update_alias")
      ? isObj(out.alias)
        ? String(out.alias.name ?? "")
        : ""
      : ""
  const aliasGone = out && out.ok === true && call.toolName === "delete_alias" ? String(out.name ?? "") : ""
  return (
    <div data-slot="chat-tool" className="chat-tool">
      <span className="chat-tool-line">
        <IconArrowRight aria-hidden="true" className="size-3 shrink-0" />
        {t("chat.toolCall", { name: call.toolName, args: args.slice(0, 200) })}
      </span>
      {pending ? (
        <ApproveCard approval={pending} />
      ) : (
        <Collapsible>
          <CollapsibleTrigger className="chat-tool-summary">{t("chat.toolResult", { name: call.toolName })}</CollapsibleTrigger>
          <CollapsibleContent>
            <pre className="chat-pre">{result === undefined ? "" : JSON.stringify(result)}</pre>
            {noteBatch && out ? <NoteUndoCard output={out} /> : null}
            {alias ? <AliasCard name={alias} kind={call.toolName === "create_alias" ? "created" : "updated"} /> : null}
            {aliasGone ? <AliasCard name={aliasGone} kind="deleted" /> : null}
          </CollapsibleContent>
        </Collapsible>
      )}
    </div>
  )
}

function AssistantMessage({ message }: { message: UIMessage }) {
  const approvals = useSyncExternalStore(subscribeApprovals, pendingApprovals)
  const reasoning = message.parts.map((p) => (p.type === "reasoning" ? p.text : "")).join("")
  const text = message.parts.map((p) => (p.type === "text" ? p.text : "")).join("")
  const calls = message.parts.map(toolCallOf).filter((c): c is ToolCallView => c !== null)
  return (
    <Message data-slot="chat-assistant">
      <MessageContent>
        {reasoning ? (
          <Collapsible className="chat-reasoning">
            <CollapsibleTrigger>{t("chat.reasoning")}</CollapsibleTrigger>
            <CollapsibleContent>
              <MarkdownView text={reasoning} />
            </CollapsibleContent>
          </Collapsible>
        ) : null}
        {text ? <MarkdownView text={text} /> : null}
        {calls.map((c) => (
          <ToolBlock key={c.toolCallId} call={c} approvals={approvals} />
        ))}
      </MessageContent>
    </Message>
  )
}

export function ChatMessages({ messages }: { messages: UIMessage[] }) {
  return (
    <>
      {messages.map((m, i) =>
        m.role === "user" ? (
          <UserMessage key={m.id ?? `u${i}`} text={userText(m)} />
        ) : m.role === "assistant" ? (
          <AssistantMessage key={m.id ?? `a${i}`} message={m} />
        ) : null,
      )}
    </>
  )
}
