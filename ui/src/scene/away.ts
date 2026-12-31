import { useLayoutEffect, useSyncExternalStore } from "react"

/** How many of what is on the page want nothing behind them: a chat, the answers of a comparison. */
let many = 0
const listeners = new Set<() => void>(), change = (by: number) => { many += by; for (const f of listeners) f() }
const subscribe = (f: () => void) => { listeners.add(f); return () => { listeners.delete(f) } }

/** No 3D picture as long as the component is there (and `on`). */
export function useNoGround(on = true): void { useLayoutEffect(() => { if (!on) return; change(1); return () => change(-1) }, [on]) }
export const useIsAway = (): boolean => useSyncExternalStore(subscribe, () => many > 0)
