/**
 * Document-level keyboard shortcuts (plan Task 4: "j k 1-4 c / Escape active
 * only on this tab, never in a field" — shared with Notes). The guards port
 * serve/web/monitor.js's keydown handler: dead while the consumer is off-screen
 * (`when` false), inside a field, or with a modifier held; Escape inside an
 * input blurs the field instead of acting. The vanilla page also skipped the
 * top bar, the chat drawer and dialogs — the closest() guard below is that.
 */
import { useEffect, useLayoutEffect, useRef } from "react"

export type ShortcutHandler = (event: KeyboardEvent) => void
export type ShortcutMap = Readonly<Record<string, ShortcutHandler>>

/** Overlay/field guard: fields type, chrome (header, dialogs, sheets) keeps its keys. */
const GUARDED = 'header, dialog, [role="dialog"], [data-slot="sheet-content"]'

function isField(el: Element): boolean {
  return (el instanceof HTMLElement && el.isContentEditable) || el.matches("input, textarea, select, [contenteditable]")
}

export function useShortcuts(map: ShortcutMap, when = true): void {
  // The listener installs once and reads the freshest map/when from a ref —
  // the same pattern usePoll uses (no ref writes during render).
  const latest = useRef({ map, when })
  useLayoutEffect(() => {
    latest.current = { map, when }
  })

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      const { map: handlers, when: active } = latest.current
      if (!active || event.metaKey || event.ctrlKey || event.altKey) return
      const target = event.target
      if (!(target instanceof Element)) return
      if (isField(target)) {
        if (event.key === "Escape" && target instanceof HTMLInputElement) target.blur()
        return
      }
      if (target.closest(GUARDED)) return
      handlers[event.key]?.(event)
    }
    document.addEventListener("keydown", onKeyDown)
    return () => document.removeEventListener("keydown", onKeyDown)
  }, [])
}
