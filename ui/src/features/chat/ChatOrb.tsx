// The quick ask (DESIGN.md §3/§7/§8): a 52px orb fixed bottom-right whose
// state — idle / thinking / streaming / approval / error — says what the chat
// is doing, with an accessible name per state and a polite live region while
// collapsed. On /chat the Chat tab IS the workspace: no orb there.
import { useEffect, useRef, useState, useSyncExternalStore } from "react"
import { useChat } from "@ai-sdk/react"
import { useLocation } from "react-router"

import { t } from "@/lib/strings"

import { ChatPanel } from "./ChatPanel"
import { chat, orbInput } from "./chatStore"
import { ORB_NAME_KEYS, orbState, orbTitle, type OrbState } from "./orbState"
import { pendingApprovals, subscribeApprovals } from "./tools"

export function ChatOrb() {
  const { pathname } = useLocation()
  if (pathname === "/chat") return null
  return <ChatOrbRoot />
}

function ChatOrbRoot() {
  const [open, setOpen] = useState(false)
  const helpers = useChat({ chat })
  useSyncExternalStore(subscribeApprovals, pendingApprovals) // the orb state counts pending approvals
  const state = orbState(orbInput({ status: helpers.status, messages: helpers.messages, error: helpers.error }, open))
  const orbRef = useRef<HTMLButtonElement>(null)
  const inputRef = useRef<HTMLTextAreaElement>(null)
  const [announcement, setAnnouncement] = useState("")
  const shownRef = useRef<OrbState>("idle")
  const wasOpenRef = useRef(false)

  // the live region while collapsed (vanilla sync())
  useEffect(() => {
    const prev = shownRef.current
    shownRef.current = state
    if (open || state === prev) return
    if (state === "approval") setAnnouncement(t("orb.announce.approval"))
    else if (state === "error") setAnnouncement(t("orb.announce.error"))
    else if (state === "idle" && (prev === "thinking" || prev === "streaming")) setAnnouncement(t("orb.announce.ready"))
  }, [state, open])

  // opening clears the failure (vanilla open(true)) and moves focus into the
  // message box; closing returns it to the orb
  useEffect(() => {
    if (open) {
      helpers.clearError()
      inputRef.current?.focus()
    } else if (wasOpenRef.current) {
      orbRef.current?.focus()
    }
    wasOpenRef.current = open
  }, [open, helpers])

  const name = t(ORB_NAME_KEYS[state])
  return (
    <div className="chat-root" data-open={open}>
      {open ? null : (
        <button
          ref={orbRef}
          type="button"
          className="chat-orb"
          data-state={state}
          aria-label={name}
          title={orbTitle(name)}
          aria-expanded="false"
          aria-controls="basalt-chat-panel"
          onClick={() => setOpen(true)}
        >
          <span className="chat-orb-ring" aria-hidden="true" />
          <span className="chat-orb-core" aria-hidden="true" />
          <span className="chat-orb-dot" aria-hidden="true" />
        </button>
      )}
      <span role="status" aria-live="polite" className="sr-only">
        {announcement}
      </span>
      {open ? <ChatPanel onClose={() => setOpen(false)} inputRef={inputRef} /> : null}
    </div>
  )
}
