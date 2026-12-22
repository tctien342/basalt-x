import { useEffect, useRef } from "react"
import { useBlocker } from "react-router"

import { Confirm } from "@/components/ui/overlay"

/** Typed text is never lost without asking. `saved` runs a navigation of the page's own, which asks nothing. */
export function useUnsaved(dirty: boolean) {
  const own = useRef(false)
  const blocker = useBlocker(({ currentLocation, nextLocation }) => dirty && !own.current && currentLocation.pathname + currentLocation.search !== nextLocation.pathname + nextLocation.search)
  useEffect(() => {
    if (!dirty) return
    const warn = (e: BeforeUnloadEvent) => { e.preventDefault() }
    window.addEventListener("beforeunload", warn)
    return () => window.removeEventListener("beforeunload", warn)
  }, [dirty])
  const saved = async (go: () => void | Promise<void>) => {
    own.current = true
    try { await go() } finally { own.current = false }
  }
  const dialog = blocker.state === "blocked"
    ? <Confirm open onOpenChange={(o) => { if (!o) blocker.reset?.() }} title="Leave without saving?" description="What you changed on this step is not saved yet." action="Discard changes" onConfirm={() => blocker.proceed?.()} />
    : null
  return { saved, dialog }
}
