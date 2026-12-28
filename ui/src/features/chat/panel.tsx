import { useNavigate } from "react-router"
import { IconPlus, IconX } from "@tabler/icons-react"
import { cn } from "cn"

import { Button, IconButton } from "@/components/ui/button"
import { Composer } from "./composer"
import { Conversation } from "./conversation"
import { DropHere } from "./files"
import { Orb } from "./orb"
import { ORB_WORDS } from "./status"
import { ThreadsButton } from "./thread-list"
import { threads, useChat, useOrb, useThreads } from "./threads"

/** The quick chat: the same conversation beside whatever page is open. `beside`: a dialog is open, which stands in the middle or on the right. */
export default function QuickPanel({ beside = false, onClose }: { beside?: boolean; onClose(): void }) {
  const navigate = useNavigate(), empty = useChat((s) => !s.messages.length)
  const at = useOrb(), current = useThreads((t) => t.current), state = at === "idle" ? "listening" : at
  return (
    <section id="quick-chat" role="dialog" aria-label="Quick chat"
      // a popover inside has handled its own Escape already
      onKeyDown={(e) => { if (e.key === "Escape" && (beside || !e.defaultPrevented)) { e.preventDefault(); onClose() } }}
      className={cn("fixed right-2 bottom-[calc(4rem+env(safe-area-inset-bottom))] z-40 flex h-[min(40rem,calc(100dvh-8.5rem))] w-100 max-w-[calc(100vw-1rem)] flex-col hud hud-solid shadow-float duration-200 ease-(--ease-out) animate-in fade-in-0 zoom-in-90 slide-in-from-bottom-4 origin-bottom-right md:right-4 md:bottom-4 md:h-[min(40rem,calc(100dvh-2rem))]", beside && "z-60 origin-bottom-left md:right-auto md:left-4")}>
      <header className="flex items-center gap-1 border-b border-line py-2 pr-2 pl-3.5">
        <Orb state={state} size={26} /><h2 className="ml-1.5 text-base font-semibold">Chat</h2><span className="mr-auto ml-1 text-sm text-fg-3">{state === "listening" ? "" : ORB_WORDS[state]}</span>
        <Button size="sm" variant="ghost" onClick={() => { onClose(); void navigate("/chat") }}>Open in Chat</Button>
        <ThreadsButton short />
        <IconButton label="New chat" size="sm" disabled={empty} onClick={threads.fresh}><IconPlus /></IconButton>
        <IconButton label="Close chat" size="sm" onClick={onClose}><IconX /></IconButton>
      </header>
      <Conversation key={current} compact />
      <div className="border-t border-line p-2 has-[textarea:focus-visible]:border-ember"><Composer key={current} bare /></div>
      <DropHere />
    </section>
  )
}
