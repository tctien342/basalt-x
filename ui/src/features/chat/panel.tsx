import { useNavigate } from "react-router"
import { IconPlus, IconX } from "@tabler/icons-react"
import { cn } from "cn"

import { Button, IconButton } from "@/components/ui/button"
import { Composer } from "./composer"
import { Conversation } from "./conversation"
import { startOver, useChat } from "./store"

/** The quick chat: the same conversation beside whatever page is open. `beside`: a dialog is open, which stands in the middle or on the right. */
export default function QuickPanel({ beside = false, onClose }: { beside?: boolean; onClose(): void }) {
  const navigate = useNavigate(), empty = useChat((s) => !s.messages.length)
  return (
    <section id="quick-chat" role="dialog" aria-label="Quick chat"
      // a popover inside has handled its own Escape already
      onKeyDown={(e) => { if (e.key === "Escape" && (beside || !e.defaultPrevented)) { e.preventDefault(); onClose() } }}
      className={cn("fixed right-2 bottom-[calc(4rem+env(safe-area-inset-bottom))] z-40 flex h-[min(40rem,calc(100dvh-8.5rem))] w-100 max-w-[calc(100vw-1rem)] flex-col hud hud-solid shadow-float duration-150 animate-in fade-in-0 slide-in-from-bottom-2 md:right-4 md:bottom-4 md:h-[min(40rem,calc(100dvh-2rem))]", beside && "z-60 md:right-auto md:left-4")}>
      <header className="flex items-center gap-1 border-b border-line py-2 pr-2 pl-3.5">
        <h2 className="mr-auto text-base font-semibold">Chat</h2>
        <Button size="sm" variant="ghost" onClick={() => { onClose(); void navigate("/chat") }}>Open in Chat</Button>
        <IconButton label="New chat" size="sm" disabled={empty} onClick={startOver}><IconPlus /></IconButton>
        <IconButton label="Close chat" size="sm" onClick={onClose}><IconX /></IconButton>
      </header>
      <Conversation compact />
      <div className="border-t border-line p-2 has-[textarea:focus-visible]:border-ember"><Composer bare /></div>
    </section>
  )
}
