// Another order for things that stand in a line or a grid: dragged by their grip, or moved with the arrow keys.
import { useEffect, useRef, useState, type KeyboardEvent, type PointerEvent, type RefObject } from "react"
import { flushSync } from "react-dom"
import { IconGripVertical } from "@tabler/icons-react"
import { cn } from "cn"

import { reduced } from "@/components/motion/clock"

/** How long the others take to make room, ms; how far the pointer goes before it is a drag and no click; how near to an edge it scrolls, and how fast at most, px and px a ms. */
const GLIDE = 160, STARTS = 5, EDGE = 48, FAST = 1

/** What can be taken hold of: with a finger or a pen only here, as the rest scrolls; the mouse also takes `data-handle`. */
export const Grip = ({ name, className }: { name: string; className?: string }) => (
  <button type="button" data-grip="" aria-label={`Move ${name}`} title="Drag it to another place, or use the left and right arrow keys"
    className={cn("relative -ml-1.5 grid h-7.5 w-4 shrink-0 cursor-grab touch-none place-items-center rounded-sm text-fg-3 select-none before:absolute before:-inset-x-1.5 before:-inset-y-1 before:content-[''] hover:text-fg active:cursor-grabbing", className)}><IconGripVertical aria-hidden="true" className="size-4" /></button>
)

const itemsOf = (box: HTMLElement) => [...box.children].filter((c): c is HTMLElement => c instanceof HTMLElement && c.dataset.item !== undefined)
const gliding = new WeakMap<Element, Animation>()
/** Lets each go from where it was seen to where it stands now. */
function glide(was: Map<HTMLElement, DOMRect>) {
  for (const el of was.keys()) gliding.get(el)?.cancel()
  if (reduced()) return
  for (const [el, from] of was) {
    const to = el.getBoundingClientRect(), x = from.left - to.left, y = from.top - to.top
    if ((x || y) && el.animate) gliding.set(el, el.animate([{ transform: `translate(${x}px, ${y}px)` }, { transform: "none" }], { duration: GLIDE, easing: "ease-out" }))
  }
}
const seen = (els: HTMLElement[]) => new Map(els.map((el) => [el, el.getBoundingClientRect()]))
function scroller(from: HTMLElement, x: boolean): HTMLElement | null {
  for (let el: HTMLElement | null = from; el; el = el.parentElement) {
    const style = getComputedStyle(el)
    if (/auto|scroll/.test(x ? style.overflowX : style.overflowY) && (x ? el.scrollWidth > el.clientWidth + 1 : el.scrollHeight > el.clientHeight + 1)) return el
  }
  return null
}

/**
 * `order`: the names (numbers) of the things from first to last. The children of `box` carry theirs as `data-item`, several may have the same and then go together.
 * They stand in the page as `laid` says and take their place by the style `order: at(id)`: a frame that is moved in the page would begin anew.
 */
export function useArrange(box: RefObject<HTMLElement | null>, order: readonly number[], onArrange: (order: number[]) => void) {
  const key = order.join(), [draft, setDraft] = useState<{ key: string; order: readonly number[] } | null>(null), [said, setSaid] = useState(""), [laid, setLaid] = useState({ order, as: order }), stop = useRef<(() => void) | null>(null)
  if (laid.order.join() !== key) {
    // one that came or went leaves the others where they stand; an order that was made elsewhere (hidden names are mixed) is also that of the page, so that the tab key does not tell the old one
    const stay = laid.order.filter((id) => order.includes(id)), same = stay.every((id, i) => id === order[i])
    setLaid({ order, as: same ? [...laid.as.filter((id) => order.includes(id)), ...order.slice(stay.length)] : order })
  }
  const now = draft?.key === key ? draft.order : order
  // what is dragged is let go when another order comes from elsewhere, and when the page is left
  useEffect(() => () => stop.current?.(), [key])

  const put = (next: readonly number[], id: number) => {
    setLaid((l) => ({ ...l, order: next }))
    onArrange([...next])
    setSaid(`Moved to place ${next.indexOf(id) + 1} of ${next.length}`)
  }

  const onPointerDown = (e: PointerEvent<HTMLElement>) => {
    const target = e.target as Element, by = target.closest<HTMLElement>("[data-grip]") ?? (e.pointerType === "mouse" && !target.closest("button, a, input") ? target.closest<HTMLElement>("[data-handle]") : null), root = box.current, item = by?.closest<HTMLElement>("[data-item]")
    if (!by || !root || item?.parentElement !== root || e.button || !e.isPrimary || stop.current || order.length < 2) return
    const id = Number(item.dataset.item), mine = itemsOf(root).filter((el) => el.dataset.item === item.dataset.item), others = itemsOf(root).filter((el) => el.dataset.item !== item.dataset.item), lead = mine[0]
    const leads = new Map<number, HTMLElement>()
    for (const el of others) if (!leads.has(Number(el.dataset.item))) leads.set(Number(el.dataset.item), el)
    const { pointerId, clientX: x0, clientY: y0 } = e, first = lead.getBoundingClientRect(), gx = x0 - first.left, gy = y0 - first.top, flat = [...leads.values()].every((el) => Math.abs(el.getBoundingClientRect().top - first.top) < 2)
    const across = scroller(root, true), down = flat ? null : scroller(root, false)
    let x = x0, y = y0, tx = 0, ty = 0, on = false, frame = 0, busy = 0, moved = false, mid = order

    /** Where it stands in the page, without what it was dragged by. */
    const stands = () => { const r = lead.getBoundingClientRect(); return { left: r.left - tx, top: r.top - ty, width: r.width, height: r.height } }
    const within = (v: number, low: number, high: number) => Math.max(low, Math.min(v, high))
    /** With the pointer, but never out of the list: there it would be cut off, and would make more and more to scroll to. */
    const follow = () => {
      const s = stands(), all = root.getBoundingClientRect()
      // columns may reach out of their grid; measured without what is dragged, which would make room for itself
      const right = Math.max(all.right, ...itemsOf(root).map((el) => s.left + el.offsetLeft - lead.offsetLeft + el.offsetWidth))
      tx = within(x - Math.min(gx, s.width), all.left, right - s.width) - s.left
      ty = flat ? 0 : within(y - Math.min(gy, s.height), all.top, all.bottom - s.height) - s.top
      for (const el of mine) el.style.transform = `translate(${tx}px, ${ty}px)`
    }
    /** Which ones stand before it where it is now: in the same row those whose middle it has passed, in another row those before the one it is over. */
    const seek = () => {
      const s = stands(), left = s.left + tx, right = left + s.width, middle = s.top + ty + s.height / 2, i = mid.indexOf(id)
      const before = (o: number) => {
        const r = leads.get(o)!.getBoundingClientRect(), was = mid.indexOf(o) < i
        if (!flat && r.bottom <= middle) return true
        if (!flat && r.top > middle) return false
        if (flat || (r.top < s.top + s.height && r.bottom > s.top)) return (r.left + r.right) / 2 < (was ? left : right)
        return (was ? r.right : r.left) < x
      }
      const rest = mid.filter((o) => o !== id), next = rest.toSpliced(rest.filter(before).length, 0, id)
      if (next.join() === mid.join()) return
      const from = seen(others)
      mid = next
      flushSync(() => setDraft({ key, order: next }))
      glide(from)
      follow()
      busy = performance.now() + (reduced() ? 0 : GLIDE)
    }
    /** At an edge, and only towards where it was dragged. */
    const scrolls = (el: HTMLElement | null, axis: "x" | "y", ms: number) => {
      if (!el) return false
      const r = el.getBoundingClientRect(), [p, from, low, high] = axis === "x" ? [x, x0, r.left, r.right] : [y, y0, r.top, r.bottom]
      const by = p < from && p < low + EDGE ? -Math.min(1, (low + EDGE - p) / EDGE) : p > from && p > high - EDGE ? Math.min(1, (p - high + EDGE) / EDGE) : 0, side = axis === "x" ? "scrollLeft" : "scrollTop", was = el[side]
      if (by) el[side] = was + Math.round(by * FAST * ms)
      return el[side] !== was
    }
    let last = performance.now()
    const tick = () => {
      frame = requestAnimationFrame(tick)
      const ms = Math.min(50, performance.now() - last), a = scrolls(across, "x", ms), b = scrolls(down, "y", ms)
      last = performance.now()
      if (a || b) { moved = true; follow() }
      if (moved && performance.now() >= busy) { moved = false; seek() }
    }

    const ends = new AbortController(), off = () => { ends.abort(); cancelAnimationFrame(frame); stop.current = null }
    const loose = () => {
      for (const el of mine) { el.style.transform = ""; delete el.dataset.held }
      for (const el of [...mine, ...others]) { void el.offsetWidth; el.style.removeProperty("transition") }
    }
    const end = (keep: boolean) => {
      off()
      if (!on) return
      const from = seen([...others, ...mine])
      // let go in the middle of a glide it counts all the same, where it is let go
      for (const el of others) gliding.get(el)?.cancel()
      if (keep) { follow(); seek() }
      flushSync(() => { if (keep && mid.join() !== key) put(mid, id); setDraft(null) })
      loose()
      glide(from)
      // the click that ends it is none
      const none = (c: Event) => { c.stopPropagation(); c.preventDefault() }
      window.addEventListener("click", none, { capture: true, once: true })
      setTimeout(() => window.removeEventListener("click", none, true), 50)
    }
    stop.current = () => { off(); loose(); setDraft(null) }
    const mineOnly = (f: (p: globalThis.PointerEvent) => void) => (p: globalThis.PointerEvent) => { if (p.pointerId === pointerId) f(p) }
    // Safari selects the text that is passed over, and at the next press begins to drag that selection itself: then no pointer event comes any more, and the thing would stay in the hand
    for (const own of ["selectstart", "dragstart"]) window.addEventListener(own, (d) => d.preventDefault(), { capture: true, signal: ends.signal })
    window.addEventListener("pointermove", mineOnly((p) => {
      x = p.clientX; y = p.clientY
      if (!on) {
        if (Math.hypot(x - x0, flat ? 0 : y - y0) < STARTS) return
        on = true
        by.setPointerCapture?.(pointerId)
        for (const el of mine) el.dataset.held = ""
        // with reduced motion all things have a very short transition: what is measured would be where they stood before
        for (const el of [...mine, ...others]) el.style.setProperty("transition", "none", "important")
        frame = requestAnimationFrame(tick)
      }
      moved = true
      follow()
    }), { signal: ends.signal })
    window.addEventListener("pointerup", mineOnly((p) => { x = p.clientX; y = p.clientY; end(true) }), { signal: ends.signal })
    window.addEventListener("pointercancel", mineOnly(() => end(false)), { signal: ends.signal })
    window.addEventListener("keydown", (k) => { if (on && k.key === "Escape") { k.preventDefault(); k.stopPropagation(); end(false) } }, { capture: true, signal: ends.signal })
  }

  const onKeyDown = (e: KeyboardEvent<HTMLElement>) => {
    const grip = (e.target as Element).closest<HTMLElement>("[data-grip]"), root = box.current, item = grip?.closest<HTMLElement>("[data-item]"), by = e.key === "ArrowLeft" ? -1 : e.key === "ArrowRight" ? 1 : 0
    if (!by || !grip || !root || item?.parentElement !== root || e.altKey || e.ctrlKey || e.metaKey || e.shiftKey || stop.current) return
    e.preventDefault()
    const id = Number(item.dataset.item), i = order.indexOf(id)
    if (i + by < 0 || i + by >= order.length) return
    const from = seen(itemsOf(root))
    flushSync(() => put(order.toSpliced(i, 1).toSpliced(i + by, 0, id), id))
    glide(from)
    grip.scrollIntoView?.({ block: "nearest", inline: "nearest" })
  }

  return { laid: laid.as, /** Its place now, also while another one is dragged. */ at: (id: number) => now.indexOf(id), said: <span aria-live="polite" className="sr-only">{said}</span>, hold: { onPointerDown, onKeyDown } }
}
