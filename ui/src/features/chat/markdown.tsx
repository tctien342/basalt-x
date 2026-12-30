// The text of a reply. lib/md builds the nodes of its words; every fenced block is drawn by block.tsx, in a place that lib/md keeps while the block grows.
import { memo, useLayoutEffect, useRef, useState, type MouseEvent } from "react"
import { createPortal } from "react-dom"

import type { CodeBlock } from "@/lib/md"
import type { Attachment } from "./attach"
import "./chat.css"
import { Block } from "./block"
import { Opened } from "./files"
import { createStream } from "./stream"

interface Place { id: number; el: HTMLElement; block: CodeBlock; settled: boolean }

/** Model text is untrusted: lib/md only ever builds DOM nodes. A growing text is drawn on from where it was. `drawn`: diagrams, charts and pages are shown as such, not only as code. */
export const Markdown = memo(function Markdown({ text, writing = false, drawn = true }: { text: string; writing?: boolean; drawn?: boolean }) {
  const box = useRef<HTMLDivElement>(null), stream = useRef<ReturnType<typeof createStream>>(null)
  const places = useRef({ all: new Map<HTMLElement, Place>(), next: 1, news: false }), [list, setList] = useState<Place[]>([])
  const [picture, setPicture] = useState<Attachment | null>(null)
  /** A picture of the reply opens like one of a question; with a key held the link does what the browser does. */
  const show = (e: MouseEvent) => {
    const a = (e.target as Element).closest<HTMLAnchorElement>("a.md-pic")
    if (!a || e.ctrlKey || e.metaKey || e.shiftKey) return
    e.preventDefault()
    if (a.href) setPicture({ name: a.download, type: "image/*", size: 0, url: a.href })
  }
  useLayoutEffect(() => {
    const p = places.current
    stream.current ??= createStream(box.current!, (first, settled) => {
      const el = document.createElement("div"), id = p.next++
      el.className = "md-own"
      const update = (block: CodeBlock, done: boolean) => { p.all.set(el, { id, el, block, settled: done }); p.news = true }
      update(first, settled)
      return { el, update }
    })
    stream.current.update(text, !writing)
    for (const el of p.all.keys()) if (!box.current!.contains(el)) { p.all.delete(el); p.news = true }
    if (p.news) { p.news = false; setList([...p.all.values()]) }
  }, [text, writing])
  return (
    <>
      <div ref={box} data-writing={writing || undefined} className="md" onClick={show} />
      {list.map((p) => createPortal(<Block lang={p.block.lang} text={p.block.text} settled={p.settled} drawn={drawn} />, p.el, String(p.id)))}
      {picture ? <Opened file={picture} onClose={() => setPicture(null)} /> : null}
    </>
  )
})
