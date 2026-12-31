import { Component, type ReactNode, type RefObject } from "react"

import { EASE_OUT, off, reduced } from "./clock"

/** In a button: when its words change, it grows or shrinks to them and they fade in. It draws nothing. */
export class Words extends Component<{ of: string; box: RefObject<HTMLElement | null> }> {
  getSnapshotBeforeUpdate(before: { of: string }) { return before.of === this.props.of || off() ? null : this.props.box.current?.offsetWidth ?? null }
  componentDidUpdate(_: unknown, __: unknown, was: number | null) {
    const el = this.props.box.current
    if (was === null || !el) return
    el.animate([{ color: "transparent" }, {}], { duration: 200, easing: EASE_OUT })
    const now = el.offsetWidth
    if (was && now && was !== now && !reduced()) el.animate({ width: [`${was}px`, `${now}px`], overflow: ["clip", "clip"] }, { duration: 200, easing: EASE_OUT })
  }
  render() { return null }
}
/** The words among the children of a button, as one text. */
export const wordsOf = (children: ReactNode): string => (Array.isArray(children) ? children.map(wordsOf).join("") : typeof children === "string" || typeof children === "number" ? String(children) : "")
