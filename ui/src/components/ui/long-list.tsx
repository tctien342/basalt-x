/** A long list of which only the rows near the view are in the page, and the box that it scrolls in. Rows may have any height and may grow; what one reads stays where it is. */
import { createContext, useContext, useImperativeHandle, useLayoutEffect, useMemo, useRef, useState, type ReactNode, type Ref } from "react"
import { IconArrowDown } from "@tabler/icons-react"
import { cn } from "cn"

import { rangeFor, rowAt, topsOf, type Anchor, type Range } from "@/lib/long-list"
import { Button } from "./button"

/** Pixels above and below the view that are drawn too; and from the ends of a list, where more of it is asked for. */
const OVER = 800, NEAR = 1500
/** Rows at first, until their place is known; and pixels beside the view while a list is new, so that it is there soon. */
const FIRST = 12, NEW = 60
/** Boxes that are kept at their end. */
const atEnd = new WeakSet<Element>()
const toEnd = (box: Element) => { if (atEnd.has(box)) box.scrollTop = box.scrollHeight }

/** Places (`place` of a list) that one had scrolled up from the end when one left: coming back, one is there again and not at the end. */
const away = new Set<string>()

/** The scroll area. `end`: it opens at its end and stays there while more comes; who scrolls up is left alone and gets a way back. `place`: that of the list in it. */
export function Follow({ end, place, back, children }: { end: boolean; place?: string; /** What the way back says, "Newest". */ back?: string; children: ReactNode }) {
  const box = useRef<HTMLDivElement>(null), inner = useRef<HTMLDivElement>(null), wants = useRef(end && !(place && away.has(place))), was = useRef(0), [far, setFar] = useState(false)
  useLayoutEffect(() => {
    const el = box.current!
    if (wants.current) { atEnd.add(el); toEnd(el) }
    const grows = new ResizeObserver(() => toEnd(el))
    grows.observe(inner.current!)
    return () => { wants.current = atEnd.has(el); if (place) away[wants.current ? "delete" : "add"](place); grows.disconnect() }
  }, [place])
  const scrolled = () => {
    const el = box.current!, left = el.scrollHeight - el.scrollTop - el.clientHeight
    // more may have come since this scrolling began: only who goes up leaves the end
    if (el.scrollTop > 0 && left < 40) atEnd.add(el); else if (el.scrollTop < was.current - 1) atEnd.delete(el)
    was.current = el.scrollTop
    setFar(left > el.clientHeight)
  }
  return (
    <div className="relative flex min-h-0 flex-1 flex-col">
      <div ref={box} data-reader data-scroll tabIndex={-1} className="min-h-0 flex-1 overflow-y-auto outline-none [overflow-anchor:none]" onScroll={scrolled}><div ref={inner}>{children}</div></div>
      {back && far ? <Button size="sm" className="arrive absolute bottom-3 left-1/2 z-20 -translate-x-1/2 shadow-float" onClick={() => { const el = box.current!; atEnd.add(el); toEnd(el) }}><IconArrowDown />{back}</Button> : null}
    </div>
  )
}

export interface LongListHandle { /** Puts a row at the top of what is read. */ go(key: string): void; /** Scrolls only as far as the row needs to be in sight. */ show(key: string): void }

interface Props<T> {
  items: readonly T[]
  keyOf(item: T): string
  /** The usual height of a row, in pixels. */
  guess: number
  label?: string
  as?: "ul" | "ol"
  className?: string
  /** Of the element around each row. */
  row?: string
  /** The rows at the end are drawn first. */
  end?: boolean
  /** A name under which the place in the list is kept while the page is open. */
  place?: string
  /** One is near the start or the end: time to load more. Asked once for a list of that length. */
  onStart?(): void
  onEnd?(): void
  /** The row that is at the top of what is read. */
  onTop?(key: string): void
  handle?: Ref<LongListHandle>
  /** Another value draws every row anew, without what was opened in it. */
  epoch?: string
  children(item: T, index: number): ReactNode
}

type Told = Pick<Props<never>, "onStart" | "onEnd" | "onTop">
interface Memory { known: Map<string, number>; anchor: Anchor | null; /** What was opened in a row, for when it is drawn again. */ stays: Map<string, unknown> }
const places = new Map<string, Memory>()
/** Of more places than this the oldest is forgotten. */
const PLACES = 40

const Row = createContext<{ stays: Map<string, unknown>; key: string } | null>(null)
/** One object as long as the row is the same, or everything that reads it would be drawn with every reading. */
function Within({ stays, id, children }: { stays: Map<string, unknown>; id: string; children: ReactNode }) {
  const row = useMemo(() => ({ stays, key: id }), [stays, id])
  return <Row value={row}>{children}</Row>
}
/** `useState` for something inside a row, which is still so after the row was out of sight. `name`: its own within the row. Outside of a long list it is `useState`. */
export function useStay<T>(name: string, begin: T): [T, (now: T) => void] {
  const row = useContext(Row), key = row ? `${row.key} ${name}` : "", [now, set] = useState<T>(() => (row?.stays.has(key) ? (row.stays.get(key) as T) : begin))
  return [now, (to) => { row?.stays.set(key, to); set(to) }]
}

/** Finds its box by itself: the next `data-scroll` above it. What lies over the top of that box says so with `data-over`. */
class Placer {
  keys: string[] = []
  tops: Float64Array = new Float64Array(1)
  range: Range = [0, 0]
  private seen = new Set<Element>()
  private grows = new ResizeObserver((all) => { if (this.heights(all)) { this.place(); this.look() } })
  private asked = { start: "", end: "" }
  private over = NEW
  private soon: ReturnType<typeof setTimeout> | undefined
  private top = ""
  /** Where `place` put the view. */
  private put = -1
  private list: HTMLElement
  private box: HTMLElement
  private memory: Memory
  private guess: number
  private props: () => Told
  private draw: (range: Range) => void
  /** What `props` gives is read when it is needed. */
  constructor(list: HTMLElement, memory: Memory, guess: number, props: () => Told, draw: (range: Range) => void) {
    this.list = list; this.memory = memory; this.guess = guess; this.props = props; this.draw = draw
    this.box = list.closest<HTMLElement>("[data-scroll]")!
    this.box.addEventListener("scroll", this.scrolled, { passive: true })
    this.soon = setTimeout(() => { this.over = OVER; this.look() }, 60)
  }
  stop() { clearTimeout(this.soon); this.box.removeEventListener("scroll", this.scrolled); this.grows.disconnect() }

  private heights(all: readonly { target: Element; borderBoxSize: readonly ResizeObserverSize[] }[]): boolean {
    let news = false
    for (const { target, borderBoxSize } of all) {
      const key = (target as HTMLElement).dataset.key!, high = borderBoxSize[0].blockSize
      if (high && target.isConnected && this.memory.known.get(key) !== high) { this.memory.known.set(key, high); news = true }
    }
    if (news) this.tops = topsOf(this.keys, this.memory.known, this.guess)
    return news
  }
  /** How far the top of `a` is below that of `b`. A panel that is still coming in is drawn a little smaller, and all in it is told so. */
  private below = (a: Element, b: Element) => (a.getBoundingClientRect().top - b.getBoundingClientRect().top) * (this.box.offsetHeight / this.box.getBoundingClientRect().height || 1)
  /** Where the view stands, counted from the top of the list. */
  private view() {
    const from = this.below(this.box, this.list) + this.under()
    return { from, to: from - this.under() + this.box.clientHeight }
  }
  private under = () => this.box.querySelector<HTMLElement>("[data-over]")?.offsetHeight ?? 0
  private rowOf = (key: string) => ([...this.list.children] as HTMLElement[]).find((r) => r.dataset.key === key)

  private scrolled = () => {
    const { from } = this.view(), rows = [...this.list.children] as HTMLElement[]
    if (!this.keys.length || !this.box.clientHeight) return
    // only told of what `place` did: rows may have grown since, and what one reads is still the same
    if (this.box.scrollTop === this.put) return this.look()
    this.put = -1
    const i = rowAt(this.tops, from), at = rows.find((r) => Number(r.dataset.i) === i)
    // a list that begins with the newest stays at its beginning, so that one sees them come
    this.memory.anchor = from <= 1 && !this.props().onStart ? null : { key: this.keys[i], by: from - (at ? this.below(at, this.list) : this.tops[i]) }
    this.look()
  }
  /** Draws other rows when the view needs them, says which one is at its top, and asks for more near the ends. */
  look() {
    if (!this.box.clientHeight) return
    const { from, to } = this.view(), next = rangeFor(this.tops, from, to, this.range, this.over), { onStart, onEnd, onTop } = this.props()
    if (next !== this.range) this.draw(next)
    const n = this.keys.length, last = this.keys[n - 1] ?? "", start = this.keys[0] ?? ""
    if (onTop && n) {
      const atLast = this.box.scrollTop > 0 && this.box.scrollHeight - this.box.scrollTop - this.box.clientHeight < 4, key = atLast ? last : this.keys[rowAt(this.tops, from + 28)]
      if (key !== this.top) { this.top = key; onTop(key) }
    }
    if (onStart && n && from < NEAR && this.asked.start !== start) { this.asked.start = start; onStart() }
    if (onEnd && n && this.tops[n] - to < NEAR && this.asked.end !== last) { this.asked.end = last; onEnd() }
  }
  /** Room for the rows that are not drawn, and the view back to where it was. */
  place() {
    const { list, box, tops, range: [first, end], memory: { anchor } } = this, n = this.keys.length
    list.style.paddingTop = `${tops[first]}px`
    list.style.paddingBottom = `${tops[n] - tops[end]}px`
    if (atEnd.has(box)) return toEnd(box)
    const i = anchor ? this.keys.indexOf(anchor.key) : -1
    if (!anchor || i < 0 || !box.clientHeight) return
    const row = this.rowOf(anchor.key), at = row ? this.below(row, list) : tops[i], off = at + anchor.by - this.view().from
    if (Math.abs(off) > 0.5) { box.scrollTop += off; this.put = box.scrollTop }
  }
  /** The rows of `range` were drawn. */
  drawn(keys: string[], range: Range) {
    this.keys = keys; this.range = range
    const rows = [...this.list.children]
    for (const r of this.seen) if (!r.isConnected || r.parentNode !== this.list) { this.grows.unobserve(r); this.seen.delete(r) }
    for (const r of rows) if (!this.seen.has(r)) { this.seen.add(r); this.grows.observe(r) }
    // read at once and not only when they are observed, so that nothing is seen at a wrong place
    for (const r of rows as HTMLElement[]) if (r.offsetHeight && !this.memory.known.has(r.dataset.key!)) this.memory.known.set(r.dataset.key!, r.offsetHeight)
    this.tops = topsOf(keys, this.memory.known, this.guess)
    this.place(); this.look()
  }
  go(key: string, by = 0) {
    const i = this.keys.indexOf(key)
    if (i < 0) return
    atEnd.delete(this.box)
    this.memory.anchor = { key, by }
    const from = this.tops[i] + by, next = rangeFor(this.tops, from, from + this.box.clientHeight, this.range, this.over)
    if (next === this.range) this.place(); else this.draw(next)
  }
  show(key: string) {
    const i = this.keys.indexOf(key), { from, to } = this.view()
    if (i < 0 || !this.box.clientHeight) return
    if (this.tops[i] < from) this.go(key)
    else if (this.tops[i + 1] > to) this.go(key, this.tops[i + 1] - this.tops[i] - (to - from))
  }
}

export function LongList<T>({ items, keyOf, guess, label, as: Tag = "ul", className, row, end = false, place, onStart, onEnd, onTop, handle, epoch = "", children }: Props<T>) {
  const list = useRef<HTMLElement>(null), placer = useRef<Placer>(null), props = useRef({ onStart, onEnd, onTop }), [stays] = useState(() => (place && places.get(place)?.stays) || new Map<string, unknown>()), own = useRef<Memory>({ known: new Map(), anchor: null, stays })
  const keys = items.map(keyOf), n = keys.length
  const [range, draw] = useState<Range>(() => {
    const at = Math.max(0, keys.indexOf((place && places.get(place)?.anchor?.key) || "") - 5)
    return end && !(place && away.has(place)) ? [Math.max(0, n - FIRST), n] : [at, at + FIRST]
  })
  useLayoutEffect(() => { props.current = { onStart, onEnd, onTop } })
  useLayoutEffect(() => {
    if (place && !places.has(place)) {
      places.set(place, own.current)
      if (places.size > PLACES) { const [old] = places.keys(); places.delete(old); away.delete(old) }
    }
    const p = new Placer(list.current!, place ? places.get(place)! : own.current, guess, () => props.current, draw)
    placer.current = p
    return () => p.stop()
  }, [guess, place])
  useLayoutEffect(() => { placer.current!.drawn(keys, [Math.min(range[0], n), Math.min(range[1], n)]) })
  useImperativeHandle(handle, () => ({ go: (key) => placer.current!.go(key), show: (key) => placer.current!.show(key) }), [])
  return (
    <Tag ref={list as never} data-still aria-label={label} className={className}>
      {items.slice(range[0], range[1]).map((item, n0) => {
        const key = keyOf(item), i = range[0] + n0
        return <li key={key + epoch} data-key={key} data-i={i} aria-setsize={n} aria-posinset={i + 1} className={cn("flow-root min-w-0", row)}><Within stays={stays} id={`${epoch} ${key}`}>{children(item, i)}</Within></li>
      })}
    </Tag>
  )
}
