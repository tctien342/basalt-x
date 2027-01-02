// The text of a reply. lib/md builds the nodes of its words; every fenced block is drawn by block.tsx, in a place that lib/md keeps while the block grows.
import { memo, useEffect, useLayoutEffect, useRef, useState, useSyncExternalStore, type MouseEvent } from "react"
import { createPortal } from "react-dom"

import { api } from "@/api/client"
import type { CodeBlock } from "@/lib/md"
import { loadNow, pictureHome } from "@/lib/picture"
import type { Attachment } from "./attach"
import "./chat.css"
import { Block } from "./block"
import { download } from "./copy"
import { Opened } from "./files"
import { createStream } from "./stream"

let asked = false
/** The file storage's address, asked for once; pictures in a text are only loaded from there. */
function usePictureHome(): string {
  useEffect(() => {
    if (asked) return
    asked = true
    void api.tools.storage().then((got) => {
      const s = (got as { storage?: { public?: string; endpoint?: string; bucket?: string } | null }).storage
      if (s?.bucket) pictureHome.set(`${s.public || s.endpoint}/${s.bucket}/`)
    }).catch(() => { asked = false })
  }, [])
  return useSyncExternalStore(pictureHome.subscribe, pictureHome.get)
}

/** The server's line over the text of a file that the model sent names the file (serve/workspace.py `send`). */
const sentAs = (el: HTMLElement): string | undefined => /^📄 (\/tmp\/.+)$/.exec(el.previousElementSibling?.textContent ?? "")?.[1]

interface Place { id: number; el: HTMLElement; block: CodeBlock; settled: boolean }

/** Model text is untrusted: lib/md only ever builds DOM nodes. A growing text is drawn on from where it was. `drawn`: diagrams, charts and pages are shown as such, not only as code. `mend`: it stands in the chat, which can be asked to mend one. `edits`: it is a reply of the open chat, whose files can be edited (edit.ts). */
export const Markdown = memo(function Markdown({ text, writing = false, drawn = true, mend = true, edits = false }: { text: string; writing?: boolean; drawn?: boolean; mend?: boolean; edits?: boolean }) {
  const box = useRef<HTMLDivElement>(null), stream = useRef<ReturnType<typeof createStream>>(null)
  const places = useRef({ all: new Map<HTMLElement, Place>(), next: 1, news: false }), [list, setList] = useState<Place[]>([])
  const [open, setOpen] = useState<{ list: Attachment[]; at: Attachment & { path?: string }; stored?: boolean } | null>(null), home = usePictureHome(), from = useRef(home)
  /** A picture or a file of the reply opens like one of a question; with a key held the link does what the browser does. */
  const show = (e: MouseEvent) => {
    const a = (e.target as Element).closest<HTMLAnchorElement>("a.md-pic, a.md-get, .md-file a")
    if (!a || e.ctrlKey || e.metaKey || e.shiftKey) return
    e.preventDefault()
    if (a.matches(".md-get")) { if (a.href) download(a.download, a.href); return }
    if (!a.matches(".md-pic")) { setOpen({ list: [], at: { name: a.download, type: "", size: 0, url: a.href, path: a.dataset.path }, stored: true }); return }
    const all = [...box.current!.querySelectorAll<HTMLAnchorElement>("a.md-pic")]
    for (const x of all) if (!x.href) loadNow(x.firstElementChild!)
    const list = all.map((x) => ({ name: x.download, type: "image/*", size: 0, url: x.href, path: x.dataset.path })), at = list[all.indexOf(a)]
    if (at.url) setOpen({ list: list.filter((x) => x.url), at })
  }
  useLayoutEffect(() => {
    const p = places.current
    // the storage's address came after the text: what looked like a stranger's picture is one of ours
    if (from.current !== home) {
      from.current = home
      if (stream.current && text.includes(home)) { box.current!.replaceChildren(); stream.current = null }
    }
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
  }, [text, writing, home])
  return (
    <>
      <div ref={box} data-writing={writing || undefined} className="md" onClick={show} />
      {list.map((p) => createPortal(<Block lang={p.block.lang} text={p.block.text} settled={p.settled} drawn={drawn} mend={mend} edits={edits} path={sentAs(p.el)} />, p.el, String(p.id)))}
      {open ? <Opened file={open.at} among={open.list} stored={open.stored} edits={edits} onGo={(at) => setOpen({ ...open, at })} onClose={() => setOpen(null)} /> : null}
    </>
  )
})
