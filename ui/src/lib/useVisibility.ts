/**
 * Document-visibility gate (plan Global Constraints: every poll loop is
 * `document.visibilityState`-gated). The vanilla tabs read `document.hidden`
 * directly; this is the React-side equivalent.
 */
import { useEffect, useState } from "react"

/** True unless the document says it is hidden (SSR-safe: no document → true). */
export function readVisibility(): boolean {
  return typeof document === "undefined" || !document.hidden
}

/** True while the document is visible; updates on `visibilitychange`. */
export function useVisibility(): boolean {
  const [visible, setVisible] = useState(readVisibility)
  useEffect(() => {
    const onChange = () => setVisible(readVisibility())
    document.addEventListener("visibilitychange", onChange)
    return () => document.removeEventListener("visibilitychange", onChange)
  }, [])
  return visible
}
