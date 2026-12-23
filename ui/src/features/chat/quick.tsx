// The round button on the other pages. It only knows chatStatus, so the chat itself loads when it is opened.
import { lazy, Suspense, useEffect, useRef, useState, useSyncExternalStore } from "react"
import { useLocation } from "react-router"
import { IconMessageCircle } from "@tabler/icons-react"
import { cn } from "cn"

import { besideOpen } from "@/components/ui/beside"
import { chatStatus, orbState, type OrbState } from "./status"

const QuickPanel = lazy(() => import("./panel"))

const NAMES: Record<OrbState, string> = { idle: "Open chat", working: "Open chat, working", approval: "Open chat, approval needed", failed: "Open chat, last request failed" }
const BORDER = { idle: "border-line-strong", working: "border-ember", approval: "border-warn", failed: "border-err" }
const MARK = { working: "size-3 bg-ember pulse-dot", approval: "size-4.5 bg-warn", failed: "size-4.5 bg-err" }

export function QuickChat() {
  const state = orbState(useSyncExternalStore(chatStatus.subscribe, chatStatus.get))
  const beside = useSyncExternalStore(besideOpen.subscribe, besideOpen.get)
  const onChat = useLocation().pathname === "/chat"
  const [open, setOpen] = useState(false), [said, setSaid] = useState("")
  const button = useRef<HTMLButtonElement>(null), before = useRef(state)
  if (open && onChat) setOpen(false)
  useEffect(() => {
    const was = before.current
    before.current = state
    if (was === state || open || onChat) return
    setSaid(state === "approval" ? "Chat: approval needed" : state === "failed" ? "Chat: the request failed" : state === "idle" && was === "working" ? "Chat: reply ready" : "")
  }, [state, open, onChat])
  const close = () => { setOpen(false); requestAnimationFrame(() => button.current?.focus()) }
  return (
    <>
      <p role="status" className="sr-only">{said}</p>
      {onChat ? null : (
        <button ref={button} type="button" aria-label={NAMES[state]} title={NAMES[state].replace("Open chat", "Chat")} aria-expanded={open} aria-controls="quick-chat" data-state={state}
          onClick={() => { setSaid(""); setOpen(true) }}
          className={cn("fixed right-3 bottom-[calc(4.25rem+env(safe-area-inset-bottom))] z-30 grid size-11 place-items-center rounded-full border bg-surface text-fg-2 shadow-float transition-colors hover:bg-raised hover:text-fg md:right-4 md:bottom-4", beside && "right-auto left-3 z-60 md:right-auto md:left-4", BORDER[state], open && "invisible")}>
          <IconMessageCircle aria-hidden="true" className="size-5.5" />
          {state === "idle" ? null : (
            <span aria-hidden="true" className={cn("absolute -top-0.5 -right-0.5 grid place-items-center rounded-full text-xs font-bold text-bg", MARK[state])}>{state === "approval" ? "!" : state === "failed" ? "×" : ""}</span>
          )}
        </button>
      )}
      {open && !onChat ? <Suspense fallback={null}><QuickPanel beside={beside} onClose={close} /></Suspense> : null}
    </>
  )
}
