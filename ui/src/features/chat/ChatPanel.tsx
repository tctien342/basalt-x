// The floating chat panel — the orb opened (DESIGN.md §3/§4): the second blur
// tier, bottom-right; a full-width bottom sheet below 520px (CSS in
// index.css). Escape collapses it; the orb owns focus return.
import type { RefObject } from "react"

import { Button } from "@/components/ui/button"
import { t } from "@/lib/strings"

import { ChatSurface } from "./ChatSurface"
import { newChat } from "./chatStore"

export function ChatPanel({ onClose, inputRef }: { onClose(): void; inputRef: RefObject<HTMLTextAreaElement | null> }) {
  return (
    <section
      id="basalt-chat-panel"
      aria-label={t("chat.title")}
      data-slot="chat-panel"
      className="chat-panel glass-panel corner-bracket"
      onKeyDown={(e) => {
        if (e.key === "Escape" && !e.defaultPrevented) {
          e.preventDefault()
          onClose()
        }
      }}
    >
      <header className="chat-hd">
        <b className="chat-ttl">{t("chat.title")}</b>
        <Button variant="ghost" size="sm" onClick={newChat}>
          {t("chat.newChat")}
        </Button>
        <Button
          variant="ghost"
          size="icon-sm"
          aria-label={t("chat.collapse")}
          title={t("chat.collapseHint")}
          onClick={onClose}
        >
          −
        </Button>
      </header>
      <ChatSurface inputRef={inputRef} />
    </section>
  )
}
