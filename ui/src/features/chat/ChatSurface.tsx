// The chat workspace body — settings row, conversation, status line and
// composer — shared by the orb's floating panel and the /chat tab; both bind
// the one chat store (DESIGN.md §3). The conversation follows the stream only
// while the reader is at the bottom (vanilla nearBottom), Enter sends and
// Shift+Enter does not.
import { useEffect, useRef, useState, useSyncExternalStore, type RefObject } from "react"
import { useChat, type UseChatHelpers } from "@ai-sdk/react"
import type { UIMessage } from "ai"

import { Button } from "@/components/ui/button"
import { t } from "@/lib/strings"

import { ChatMessages } from "./ChatMessages"
import { toolCallsOf } from "./bridgeTransport"
import {
  MAX_ROUNDS,
  chat,
  getChatSettings,
  newChat,
  roundCapHit,
  setChatEffort,
  setChatModel,
  setChatTemp,
  stopChat,
  subscribeChatSettings,
  subscribeChatStatus,
  getChatStatus,
  EFFORTS,
} from "./chatStore"

function ChatSettingsRow() {
  const settings = useSyncExternalStore(subscribeChatSettings, getChatSettings)
  return (
    <div data-slot="chat-settings" className="chat-settings-row">
      <select
        aria-label={t("chat.model")}
        title={t("chat.model")}
        value={settings.model}
        onChange={(e) => setChatModel(e.target.value)}
      >
        {settings.models.map((id) => (
          <option key={id} value={id}>
            {id}
          </option>
        ))}
      </select>
      <select
        aria-label={t("chat.effort")}
        title={t("chat.effort")}
        value={settings.effort}
        onChange={(e) => setChatEffort(e.target.value)}
      >
        {EFFORTS.map((effort) => (
          <option key={effort} value={effort}>
            {effort}
          </option>
        ))}
      </select>
      <input
        type="number"
        min="0"
        max="2"
        step="0.1"
        aria-label={t("chat.temp")}
        title={t("chat.temp")}
        className="chat-temp"
        defaultValue={settings.temp}
        onChange={(e) => setChatTemp(parseFloat(e.target.value))}
      />
    </div>
  )
}

/** The status line (vanilla setStatus): errors first, then Stopped/round cap,
 * empty replies, the running tool and "Thinking…" while busy. */
function StatusLine({ helpers }: { helpers: UseChatHelpers<UIMessage> }) {
  const status = useSyncExternalStore(subscribeChatStatus, getChatStatus)
  const last = helpers.messages[helpers.messages.length - 1]
  const pendingTool =
    last && last.role === "assistant"
      ? toolCallsOf(last).find((c) => c.state !== "output-available" && c.state !== "output-error")
      : undefined
  const busy = helpers.status === "submitted" || helpers.status === "streaming"
  let message: string | null = null
  let err = false
  if (helpers.error) {
    message = helpers.error.message
    err = true
  } else if (status.message) message = status.message
  else if (roundCapHit(helpers.messages)) message = t("chat.roundsCap", { n: MAX_ROUNDS })
  else if (last && last.role === "assistant" && last.parts.length === 0 && helpers.status === "ready") message = t("chat.emptyReply")
  else if (busy && pendingTool) message = t("chat.toolStatus", { name: pendingTool.toolName })
  else if (busy) message = `${t("chat.thinking")}…`
  return <div data-slot="chat-status" className={err ? "chat-status chat-status-err" : "chat-status"}>{message ?? ""}</div>
}

export function ChatSurface({ inputRef }: { inputRef?: RefObject<HTMLTextAreaElement | null> }) {
  // throttle 50 ms: the vanilla RENDER_MS — a streaming turn re-renders the
  // conversation at most every 50 ms (md.ts view keeps the settled blocks).
  const helpers = useChat({ chat, throttle: 50 })
  const logRef = useRef<HTMLDivElement>(null)
  const stickRef = useRef(true)
  const [draft, setDraft] = useState("")

  useEffect(() => {
    const el = logRef.current
    if (el && stickRef.current) el.scrollTop = el.scrollHeight
  }, [helpers.messages])

  const onScroll = () => {
    const el = logRef.current
    if (!el) return
    stickRef.current = !(el.scrollHeight - el.scrollTop - el.clientHeight > 60)
  }

  const busy = helpers.status === "submitted" || helpers.status === "streaming"
  const send = () => {
    const text = draft.trim()
    if (!text) return
    setDraft("")
    stickRef.current = true
    void helpers.sendMessage({ text })
  }

  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <ChatSettingsRow />
      <div ref={logRef} onScroll={onScroll} role="log" data-slot="chat-log" className="chat-log">
        {helpers.messages.length === 0 ? (
          <div className="chat-empty">{t("chat.askHint")}</div>
        ) : (
          <ChatMessages messages={helpers.messages} />
        )}
      </div>
      <StatusLine helpers={helpers} />
      <div className="chat-form">
        <textarea
          ref={inputRef}
          rows={2}
          value={draft}
          placeholder={t("chat.placeholder")}
          aria-label={t("chat.message")}
          onChange={(e) => setDraft(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
              e.preventDefault()
              if (!busy) send()
            }
          }}
          className="chat-input"
        />
        <Button variant={busy ? "destructive" : "default"} size="sm" onClick={busy ? () => void stopChat() : send}>
          {busy ? t("chat.stop") : t("chat.send")}
        </Button>
      </div>
    </div>
  )
}
