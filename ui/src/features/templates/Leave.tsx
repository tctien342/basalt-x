/** Leaving with text that is not saved asks first. The text itself stays in this browser either way (drafts.ts), unless one throws it away. */
import { useEffect, useRef } from "react"
import { useBlocker } from "react-router"

import { Button } from "@/components/ui/button"
import { Modal } from "@/components/ui/overlay"

export function useLeave(dirty: boolean, { save, drop }: { /** False: it was not saved. */ save(): Promise<boolean>; drop(): void }) {
  const free = useRef(false), blocker = useBlocker(({ currentLocation, nextLocation }) => dirty && !free.current && currentLocation.pathname !== nextLocation.pathname)
  useEffect(() => {
    if (!dirty) return
    const warn = (e: BeforeUnloadEvent) => { e.preventDefault() }
    window.addEventListener("beforeunload", warn)
    return () => window.removeEventListener("beforeunload", warn)
  }, [dirty])
  /** Goes on without a question: the template was deleted, or the page itself moves on. */
  const freely = (go: () => void) => { free.current = true; go(); free.current = false }
  const dialog = blocker.state === "blocked" ? (
    <Modal open onOpenChange={(o) => { if (!o) blocker.reset?.() }} title="Leave without saving?" description="What you changed is not saved yet. It can wait here in this browser until you come back."
      footer={<div className="flex flex-wrap justify-end gap-2"><Button variant="danger" onClick={() => { drop(); blocker.proceed?.() }}>Discard changes</Button><Button onClick={() => blocker.proceed?.()}>Leave, keep the text</Button><Button variant="primary" onClick={() => void save().then((ok) => (ok ? blocker.proceed?.() : blocker.reset?.()))}>Save and leave</Button></div>} />
  ) : null
  return { freely, dialog }
}
