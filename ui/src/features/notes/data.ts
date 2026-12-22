import { useEffect, useLayoutEffect, useRef, useState } from "react"

/**
 * One request's answer. `id` says what is asked for: another id starts empty. `version` says when to ask again: the
 * answer on screen stays until the new one is here, also when asking fails. An answer slower than the next version
 * still shows, so a busy engine cannot keep the page empty.
 */
export function useLoad<T>(id: string | null, version: string, load: () => Promise<T>): { data: T | undefined; error: unknown } {
  const [state, setState] = useState<{ id?: string; data?: T; error?: unknown }>({})
  const latest = useRef({ id, load }), asked = useRef(0), shown = useRef(0)
  useLayoutEffect(() => { latest.current = { id, load } })
  useEffect(() => {
    if (id === null || !version) return
    const mine = ++asked.current
    const take = (next: (s: typeof state) => typeof state) => {
      if (mine < shown.current || latest.current.id !== id) return
      shown.current = mine
      setState(next)
    }
    latest.current.load().then(
      (data) => take(() => ({ id, data })),
      (error: unknown) => take((s) => ({ id, data: s.id === id ? s.data : undefined, error })),
    )
  }, [id, version])
  return id !== null && state.id === id ? { data: state.data, error: state.error } : { data: undefined, error: undefined }
}

export const message = (e: unknown): string => (e instanceof Error ? e.message : String(e))
