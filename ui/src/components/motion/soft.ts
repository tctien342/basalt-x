/**
 * What comes or goes within a page that is already there moves by itself, with nothing said about it in the page: a line, a note or a section
 * makes room and closes up again, a word, a button or a whole page's worth of content appears. One observer sees exactly what came or went alone;
 * what comes along with the page around it has no movement of its own. Nothing waits: the real thing is in the page or out of it at once, and
 * what still closes is a copy.
 *
 * Left alone: what has an animation of its own, the rows in `Rows` (other rows of a list only appear), texts and code that are being written, everything in
 * `data-still`, and a box whose content changes again and again. `data-opens` on an element asks for it also there.
 */
import { EASE_OUT, off, reduced } from "./clock"

const STILL = "[data-still], [data-ghost], .md, .cm-editor, .chat-scroll, svg"
/** More than so many changes in one box within this time, in ms, and it holds still: a figure that comes and goes every second does not dance. */
const OFTEN = 4, WHILE = 5000
/** To measure or copy more elements than this would cost more than it shows. */
const HEAVY = 600

/** Where boxes were scrolled to: one that is taken out has forgotten it. */
const scrolled = new WeakMap<Node, number>()
const changes = new WeakMap<Node, number[]>()

const asks = (el: HTMLElement) => el.dataset.opens !== undefined
const isRow = (el: HTMLElement, box: Element) => /^(LI|TR|OPTION)$/.test(el.tagName) || [...box.children].some((c) => c !== el && c.tagName === el.tagName && c.className === el.className && !(c as HTMLElement).dataset.ghost)

function moves(el: HTMLElement, box: Element): boolean {
  if (asks(el)) return true
  // a page or a view comes in as a whole, by its own rule
  if (el.matches("[data-page], .swap")) return false
  if (box.matches("[data-rows]") || !box.closest("#main, [role=dialog]") || box.closest(STILL) || el.matches(STILL) || el.dataset.comes !== undefined) return false
  const now = performance.now(), lately = (changes.get(box) ?? []).filter((t) => now - t < WHILE)
  // what one act changes counts once
  if (now - (lately.at(-1) ?? -Infinity) > 50) lately.push(now)
  changes.set(box, lately)
  return lately.length <= OFTEN
}

/** How it stands while it takes no room; the gap of the box around it goes along. Null for what has no height to give, or too much: that only fades. */
function shut(el: HTMLElement): Keyframe | null {
  const box = getComputedStyle(el.parentElement!), own = getComputedStyle(el)
  if (el.offsetHeight > innerHeight * 0.6 || /absolute|fixed|sticky/.test(own.position) || !/^(block|flex|grid|flow-root)$/.test(own.display) || box.display.endsWith("grid") || (box.display.endsWith("flex") && box.flexDirection.startsWith("row"))) return null
  return { height: "0px", minHeight: "0px", paddingTop: "0px", paddingBottom: "0px", marginTop: "0px", marginBottom: `${-(parseFloat(box.rowGap) || 0)}px`, opacity: 0, overflow: "clip" }
}

function come(el: HTMLElement) {
  // called back before it was closed
  for (const near of [el.nextElementSibling, el.previousElementSibling]) if (near instanceof HTMLElement && near.dataset.ghost === "opens" && near.className === el.className) near.remove()
  // before anything is measured: that lays all of it out
  if (el.getElementsByTagName("*").length > HEAVY || el.getAnimations().length || !el.offsetHeight) return
  const from = reduced() || isRow(el, el.parentElement!) ? null : shut(el)
  if (from) el.animate([from, { height: `${el.offsetHeight}px`, overflow: "clip" }], { duration: 200, easing: EASE_OUT })
  else el.animate({ opacity: [0, 1] }, { duration: 140, easing: "ease-out" })
}

function go(el: HTMLElement, { target, nextSibling: next, previousSibling: before }: MutationRecord) {
  const box = target as HTMLElement
  if (el.getElementsByTagName("*").length > HEAVY || !el.textContent || isRow(el, box)) return
  const copy = el.cloneNode(true) as HTMLElement, all = [copy, ...copy.getElementsByTagName("*")]
  const tops = [el, ...el.getElementsByTagName("*")].map((was) => scrolled.get(was))
  for (const inner of all) { inner.removeAttribute("role"); if (!inner.closest("svg")) inner.removeAttribute("id") }
  for (const live of copy.querySelectorAll<HTMLElement>("iframe, video, audio, canvas")) { const blank = document.createElement("div"); blank.className = live.className; blank.style.cssText = live.style.cssText; live.replaceWith(blank) }
  copy.dataset.ghost = "opens"; copy.inert = true; copy.setAttribute("aria-hidden", "true")
  box.insertBefore(copy, next?.parentNode === box ? next : before?.parentNode === box ? before.nextSibling : null)
  tops.forEach((top, i) => { if (top) all[i].scrollTop = top })
  const to = shut(copy)
  // in a row, or as a word, it would hold its place empty
  if (!to || reduced()) { copy.remove(); return }
  void copy.animate([{ height: `${copy.offsetHeight}px`, overflow: "clip" }, to], { duration: 170, easing: EASE_OUT, fill: "forwards" }).finished.catch(() => {}).then(() => copy.remove())
}

/** Begins to watch the whole document; the frame of the console does so once. */
export function watchSoft(): () => void {
  const watch = new MutationObserver((records) => {
    if (off()) return
    const came = new Set<HTMLElement>(), went = new Map<HTMLElement, MutationRecord>()
    for (const r of records) {
      for (const n of r.addedNodes) if (n instanceof HTMLElement && !n.dataset.ghost) came.add(n)
      for (const n of r.removedNodes) if (n instanceof HTMLElement && !n.dataset.ghost) went.set(n, r)
    }
    // what only changed its place was taken out and put in again
    for (const [el, r] of went) if (!el.isConnected && !came.has(el) && r.target.isConnected && moves(el, r.target as Element)) go(el, r)
    for (const el of came) if (el.isConnected && !went.has(el) && moves(el, el.parentElement!)) come(el)
  })
  const kept = (e: Event) => { if (e.target instanceof Element) scrolled.set(e.target, e.target.scrollTop) }
  watch.observe(document.body, { childList: true, subtree: true })
  document.addEventListener("scroll", kept, { capture: true, passive: true })
  return () => { watch.disconnect(); document.removeEventListener("scroll", kept, { capture: true }) }
}
