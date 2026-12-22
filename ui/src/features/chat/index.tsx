// The Chat tab (/chat): the chat workspace (DESIGN.md §3). The orb hides on
// this route — the tab IS the workspace — and both bind the one chat store
// (features/chat/chatStore).
import { Button } from "@/components/ui/button"
import { t } from "@/lib/strings"

import { ChatSurface } from "./ChatSurface"
import { newChat } from "./chatStore"

export default function ChatPage() {
  return (
    <section
      aria-label={t("chat.title")}
      data-slot="chat-tab"
      className="glass-panel corner-bracket flex h-full min-h-0 flex-col overflow-hidden"
    >
      <header className="chat-hd">
        <b className="chat-ttl">{t("chat.title")}</b>
        <span className="flex-1" aria-hidden="true" />
        <Button variant="ghost" size="sm" onClick={newChat}>
          {t("chat.newChat")}
        </Button>
      </header>
      <ChatSurface />
    </section>
  )
}
