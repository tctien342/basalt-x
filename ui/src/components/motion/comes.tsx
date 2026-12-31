import { useLayoutEffect, useRef } from "react"

import { off } from "./clock"

/** What a floating thing is: which way it comes and goes (`[data-comes]` in motion.css). */
export type Kind = "scrim" | "dialog" | "sheet" | "foot" | "corner" | "menu" | "tip"

const going = new Map<Kind, { part: HTMLElement; of: HTMLElement }>()
/** What cannot be shown twice without beginning anew: its place is kept, it is left empty. */
const LIVE = "iframe, video, audio, object, embed"

/** A picture of `el` as it stands now, that nobody can reach: React takes the real one away at once. */
function pictureOf(el: HTMLElement): { root: HTMLElement; part: HTMLElement } {
  const outer = el.closest<HTMLElement>("[data-radix-popper-content-wrapper]") ?? el
  el.dataset.goes = ""
  const root = outer.cloneNode(true) as HTMLElement, part = root.dataset.goes === "" ? root : root.querySelector<HTMLElement>("[data-goes]")!
  delete el.dataset.goes
  const was = outer.getElementsByTagName("*"), now = [...root.getElementsByTagName("*")]
  now.forEach((copy, i) => {
    const from = was[i]
    if (from.scrollTop || from.scrollLeft) (copy as HTMLElement).dataset.scrolled = `${from.scrollLeft},${from.scrollTop}`
    if (from instanceof HTMLCanvasElement && from.width && from.height) (copy as HTMLCanvasElement).getContext("2d")?.drawImage(from, 0, 0)
    copy.removeAttribute("role")
    if (!copy.closest("svg")) copy.removeAttribute("id")
  })
  for (const copy of root.querySelectorAll(LIVE)) { const blank = document.createElement("div"); blank.className = copy.className; copy.replaceWith(blank) }
  root.removeAttribute("id"); root.removeAttribute("role")
  root.dataset.ghost = "1"; root.inert = true; root.setAttribute("aria-hidden", "true"); root.style.pointerEvents = "none"
  return { root, part }
}

function leave(kind: Kind, el: HTMLElement) {
  if (off() || !el.isConnected) return
  const { opacity, transform } = getComputedStyle(el)
  if (opacity === "0") return
  const { root, part } = pictureOf(el)
  // from where it stands: it may have been on its way in
  part.style.setProperty("--from-o", opacity); part.style.setProperty("--from-t", transform)
  part.classList.add("goes")
  document.body.append(root)
  for (const box of root.querySelectorAll<HTMLElement>("[data-scrolled]")) { const [x, y] = box.dataset.scrolled!.split(",").map(Number); box.scrollTo({ left: x, top: y, behavior: "instant" }) }
  going.get(kind)?.part.closest("[data-ghost]")?.remove()
  going.set(kind, { part, of: el })
  const end = () => { root.remove(); if (going.get(kind)?.part === part) going.delete(kind) }
  part.addEventListener("animationend", (e) => { if (e.target === part) end() })
  setTimeout(end, 600)   // a tab that is hidden meanwhile holds its animations
}

function enter(kind: Kind, el: HTMLElement) {
  const last = going.get(kind)?.part, itself = going.get(kind)?.of === el   // React's strict mode takes every effect back once
  // the same one again before it was gone, or another dimming of the page: it goes on from there
  if (!last || (!itself && kind !== "scrim" && (last.offsetWidth !== el.offsetWidth || last.offsetHeight !== el.offsetHeight))) return
  if (!itself) {
    const { opacity, transform } = getComputedStyle(last)
    el.style.setProperty("--from-o", opacity); el.style.setProperty("--from-t", transform)
  }
  last.closest("[data-ghost]")?.remove()
  going.delete(kind)
}

/**
 * First in something that floats: it comes in the way of its `kind` and goes the same way, whether it is closed with `open={false}`
 * or simply no longer drawn. Nothing waits for that: the real one is gone at once, with its focus and its lock on the page; what fades is a picture.
 */
export function Comes({ kind }: { kind: Kind }) {
  const at = useRef<HTMLElement>(null)
  useLayoutEffect(() => {
    const el = at.current!.parentElement!
    el.dataset.comes = kind
    enter(kind, el)
    return () => leave(kind, el)
  }, [kind])
  return <i ref={at} hidden aria-hidden="true" />
}
