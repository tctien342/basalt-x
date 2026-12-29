import { useCallback, useEffect, useLayoutEffect, useRef, useState, type CSSProperties, type RefObject } from "react"

import { nextPlace, still } from "./clock"

/** The style of something with `arrive` or `arrive-plate`: things that come in together do so one after the other. */
export function useArrival(): CSSProperties {
  const [i] = useState(nextPlace)
  return { "--i": i } as CSSProperties
}

/** Lights the element up once whenever `signal` changes, not when it is first shown. `undefined` = no reading yet. */
export function usePulse(ref: RefObject<HTMLElement | null>, signal: unknown): void {
  const seen = useRef(signal), at = useRef(-Infinity)
  useEffect(() => {
    const first = seen.current === undefined, same = Object.is(seen.current, signal)
    seen.current = signal
    if (first || same || signal === undefined || still() || performance.now() - at.current < 900) return
    at.current = performance.now()
    ref.current?.animate({ opacity: [0, 1, 0], offset: [0, 0.18, 1] }, { duration: 1100, easing: "ease-out" })
  }, [ref, signal])
}

/** Puts `ref` where the marked (`data-on`) element of its parent is, and lets it glide there afterwards. */
export function useGlide(ref: RefObject<HTMLElement | null>): void {
  const placed = useRef(false), at = useRef<string | null>(null)
  const put = useCallback((glide: boolean) => {
    const me = ref.current, on = me?.parentElement!.querySelector<HTMLElement>("[data-on]")
    if (!me) return   // the observer may call once more after the mark has gone
    const to = on && { transform: `translate(${on.offsetLeft}px, ${on.offsetTop}px)`, width: `${on.offsetWidth}px`, height: `${on.offsetHeight}px` }, now = to ? Object.values(to).join() : ""
    // writing the same again would have the page laid out once more
    if (now === at.current) return
    at.current = now
    me.style.opacity = on ? "1" : "0"
    if (!to) return
    me.style.transition = glide && placed.current ? "" : "none"
    Object.assign(me.style, to)
    if (on.offsetWidth) placed.current = true
  }, [ref])
  // It looks for itself: under the React Compiler a mark whose own props stay the same is not drawn again when the choice beside it changes.
  useLayoutEffect(() => {
    put(false)
    const box = ref.current!.parentElement!, moved = new MutationObserver(() => put(true))
    moved.observe(box, { subtree: true, childList: true, characterData: true, attributeFilter: ["data-on"] })
    return () => moved.disconnect()
  }, [ref, put])
  useEffect(() => {
    if (typeof ResizeObserver === "undefined") return
    let first = true   // it calls once at the beginning
    const watch = new ResizeObserver(() => { if (first) first = false; else put(false) })
    watch.observe(ref.current!.parentElement!)
    return () => watch.disconnect()
  }, [ref, put])
}
