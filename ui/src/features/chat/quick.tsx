// The round button on the other pages. It only knows chatStatus, so the chat itself loads when it is opened.
import { lazy, Suspense, useEffect, useRef, useState, useSyncExternalStore } from "react"
import { createPortal } from "react-dom"
import { useLocation } from "react-router"
import { cn } from "cn"

import { besideSeat } from "@/components/ui/beside"
import { Orb } from "./orb"
import { chatStatus, ORB_WORDS, orbState, quickChat, type OrbState } from "./status"

const QuickPanel = lazy(() => import("./panel"))

/** These wait for the user, so their word stands beside the button. */
const WAITS: ReadonlySet<OrbState> = new Set(["approval", "done", "failed"])
const name = (s: OrbState) => (s === "idle" ? "Open chat" : `Open chat, ${ORB_WORDS[s].toLowerCase()}`)

export function QuickChat() {
  const state = orbState(useSyncExternalStore(chatStatus.subscribe, chatStatus.get))
  const seat = useSyncExternalStore(besideSeat.subscribe, besideSeat.get)
  const onChat = /^\/chat(?:\/|$)/.test(useLocation().pathname)
  const [open, setOpen] = useState(false), [said, setSaid] = useState("")
  const button = useRef<HTMLButtonElement>(null), before = useRef(state)
  const press = useSyncExternalStore(quickChat.subscribe, quickChat.get), [seen, setSeen] = useState(press)
  if (press !== seen) { setSeen(press); setOpen(true); setSaid("") }
  if (open && onChat) setOpen(false)
  useEffect(() => {
    const was = before.current
    before.current = state
    if (was === state || open || onChat) return
    setSaid(state === "approval" ? "Chat: approval needed" : state === "failed" ? "Chat: the request failed" : state === "done" ? "Chat: reply ready" : "")
  }, [state, open, onChat])
  const close = () => { setOpen(false); requestAnimationFrame(() => button.current?.focus()) }
  const orb = (
        <button ref={button} type="button" aria-label={name(state)} title={name(state).replace("Open chat", "Chat")} aria-expanded={open} aria-controls="quick-chat" data-state={state}
          onClick={() => { setSaid(""); setOpen(true) }}
          className={cn(!seat && "shadow-float fixed right-3 bottom-[calc(4.25rem+env(safe-area-inset-bottom))] z-30 md:right-4 md:bottom-4", "flex h-12 items-center rounded-full border border-line-strong bg-surface text-fg-2 transition-[background-color,scale] hover:bg-raised hover:text-fg active:scale-95", open && "invisible")}>
          {WAITS.has(state) ? <span key={state} aria-hidden="true" className={cn("arrive pr-1.5 pl-4 font-medium text-fg", seat && "max-sm:hidden")}>{ORB_WORDS[state]}</span> : null}
          <Orb state={state} size={38} className="m-1" />
        </button>
  )
  return (
    <>
      <p role="status" className="sr-only">{said}</p>
      {onChat ? null : seat ? createPortal(orb, seat) : orb}
      {open && !onChat ? <Suspense fallback={null}><QuickPanel beside={!!seat} onClose={close} /></Suspense> : null}
    </>
  )
}
