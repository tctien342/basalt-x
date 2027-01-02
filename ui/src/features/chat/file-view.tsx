// A file of the owner's storage in the window of files.tsx. Nothing of it is asked for before it is opened; it comes by way of our server (serve/api/tools.py, serve/file_view.py), as the page may not read another host.
import { useEffect, useRef, useState, type ReactNode } from "react"
import { IconZoomIn, IconZoomOut } from "@tabler/icons-react"
import { cn } from "cn"

import { api } from "@/api/client"
import { IconButton } from "@/components/ui/button"
import { decode, extOf } from "./attach"
import { Block } from "./block"
import { Markdown } from "./markdown"
import { csvRows, SHOWN_ROWS } from "./csv"

const MIB = 1 << 20, TEXT_MOST = 3 * MIB, PICTURE_MOST = 64 * MIB
/** Characters that are drawn; a page runs whole. */
const CHARS = 200_000
const PICTURE = /^(?:png|jpe?g|webp|gif|avif|bmp)$/, VIDEO = /^(?:mp4|webm|mov)$/, SOUND = /^(?:mp3|wav|ogg|m4a|flac)$/, OFFICE = /^(?:docx|xlsx|pptx)$/, PAGE = /^(?:html?|svg)$/

/** What `read` gives, or why it cannot; reading ends with the window. */
function useRead<T>(read: (signal: AbortSignal) => Promise<T>): { got?: T; why?: string } {
  const [state, setState] = useState<{ got?: T; why?: string }>({}), how = useRef(read)
  useEffect(() => {
    const stop = new AbortController()
    how.current(stop.signal).then((got) => setState({ got }), (e: unknown) => { if (!stop.signal.aborted) setState({ why: e instanceof Error ? e.message : String(e) }) })
    return () => stop.abort()
  }, [])
  return state
}

async function bytes(url: string, most: number, signal: AbortSignal): Promise<Uint8Array<ArrayBuffer>> {
  const r = await api.tools.storedFile(url, signal)
  if (Number(r.headers.get("Content-Length")) > most) { void r.body?.cancel(); throw new Error("This file is too large to show here. Download it to open it.") }
  return new Uint8Array(await r.arrayBuffer())
}

const Said = ({ children, alert }: { children: ReactNode; alert?: boolean }) => <p role={alert ? "alert" : "status"} className="grid min-h-40 place-items-center text-center text-base text-pretty text-fg-3">{children}</p>
const scroll = "h-[65dvh] overflow-auto rounded-md bg-raised"

/** A picture, a video or a sound. */
function Media({ url, name }: { url: string; name: string }) {
  const ext = extOf(name)
  const { got, why } = useRead((signal) => bytes(url, PICTURE_MOST, signal)), [src, setSrc] = useState("")
  useEffect(() => {
    if (!got) return
    const made = URL.createObjectURL(new Blob([got], { type: VIDEO.test(ext) ? `video/${ext.replace("mov", "mp4")}` : SOUND.test(ext) ? `audio/${ext.replace("mp3", "mpeg").replace("m4a", "mp4")}` : `image/${ext.replace("jpg", "jpeg")}` }))
    setSrc(made)
    return () => URL.revokeObjectURL(made)
  }, [got, ext])
  return why ? <Said alert>{why}</Said> : !src ? <Said>Reading the file…</Said>
    : VIDEO.test(ext) ? <video src={src} controls className="mx-auto max-h-[65dvh] max-w-full rounded-md" /> : SOUND.test(ext) ? <audio src={src} controls aria-label={name} className="w-full" />
    : <img src={src} alt={name} className="mx-auto max-h-[65dvh] max-w-full rounded-md object-contain" />
}

/** A page is drawn by the server once it is in sight and stays there: whoever scrolls past asks for nothing. */
function Page({ url, number, shape, onFirst }: { url: string; number: number; shape: string; onFirst(pages: number, shape: string): void }) {
  const box = useRef<HTMLDivElement>(null), [image, setImage] = useState(""), [drawn, setDrawn] = useState(false), [why, setWhy] = useState(""), first = useRef(onFirst)
  useEffect(() => {
    const stop = new AbortController(), el = box.current!
    let wait: ReturnType<typeof setTimeout> | undefined
    const load = () => {
      seen?.disconnect()
      api.tools.storedPage(url, number, stop.signal).then((got) => {
        setImage(got.image)
        if (number === 1) first.current(got.pages, "")
      }, (e: unknown) => { if (!stop.signal.aborted) setWhy(e instanceof Error ? e.message : String(e)) })
    }
    const seen = number === 1 ? null : new IntersectionObserver((all) => {
      clearTimeout(wait)
      if (all.at(-1)!.isIntersecting) wait = setTimeout(load, 120)
    }, { root: el.closest("[role=region]"), rootMargin: "50% 0px" })
    if (seen) seen.observe(el)
    else load()
    return () => { clearTimeout(wait); seen?.disconnect(); stop.abort() }
  }, [url, number])
  return (
    <div ref={box} className="mx-auto mb-2 last:mb-0" style={drawn ? undefined : { aspectRatio: shape }}>
      {image ? <img src={image} alt={`Page ${number}`} onLoad={(e) => { setDrawn(true); if (number === 1) first.current(0, `${e.currentTarget.naturalWidth} / ${e.currentTarget.naturalHeight}`) }} className="block w-full rounded-sm" /> : <Said alert={!!why}>{why || `Page ${number}…`}</Said>}
    </div>
  )
}

function Pdf({ url }: { url: string }) {
  const [pages, setPages] = useState(0), [shape, setShape] = useState("210 / 297"), [large, setLarge] = useState(false)
  return (
    <>
      <div className="mb-2 flex min-h-7.5 items-center justify-between text-sm text-fg-3">
        <span className="num">{pages ? `${pages} ${pages === 1 ? "page" : "pages"}` : "Reading the file…"}</span>
        <IconButton label={large ? "Fit the width" : "Larger"} size="sm" aria-pressed={large} onClick={() => setLarge(!large)}>{large ? <IconZoomOut /> : <IconZoomIn />}</IconButton>
      </div>
      <div tabIndex={0} role="region" aria-label="Pages" className={cn(scroll, "p-2")}>
        <div className={cn(large ? "w-[200%] sm:w-[160%]" : "mx-auto max-w-200")}>
          {Array.from({ length: pages || 1 }, (_, i) => <Page key={i} url={url} number={i + 1} shape={shape} onFirst={(n, as) => { if (n) setPages(n); if (as) setShape(as) }} />)}
        </div>
      </div>
    </>
  )
}

function Office({ url }: { url: string }) {
  const { got, why } = useRead((signal) => api.tools.storedText(url, signal))
  if (why) return <Said alert>{why}</Said>
  if (!got) return <Said>Reading the file…</Said>
  return (
    <>
      <p className="mb-2 text-sm text-fg-3">Only the text{got.cut ? ", up to 200,000 characters" : ""}. Download the file to see its layout.</p>
      <pre tabIndex={0} className="max-h-[65dvh] overflow-auto rounded-md bg-raised px-3 py-2 font-sans text-base whitespace-pre-wrap [overflow-wrap:anywhere]">{got.text.trim() || "There is no text in it."}</pre>
    </>
  )
}

function Table({ text, ext }: { text: string; ext: string }) {
  const { rows, more } = csvRows(text, ext === "tsv" ? "\t" : undefined), [head = [], ...body] = rows
  return (
    <div className="md">
      {more ? <p className="text-sm text-fg-3">The first {SHOWN_ROWS} rows. Download the file for all of them.</p> : null}
      <div tabIndex={0} role="region" aria-label="Rows" className="md-table max-h-[65dvh] overflow-y-auto">
        <table>
          <thead><tr>{head.map((c, i) => <th key={i}>{c}</th>)}</tr></thead>
          <tbody>{body.map((r, i) => <tr key={i}>{r.map((c, k) => <td key={k}>{c}</td>)}</tr>)}</tbody>
        </table>
      </div>
    </div>
  )
}

/** A Markdown text or a table as it reads, also in the reply itself (block.tsx). */
export function Written({ text, ext }: { text: string; ext: string }) {
  return <div className="max-h-[65dvh] overflow-y-auto px-3.5 py-2.5">{ext === "csv" ? <Table text={text} ext={ext} /> : <Markdown text={text} mend={false} />}</div>
}

function Text({ url, ext, path, onAsked }: { url: string; ext: string; path?: string; onAsked?(): void }) {
  const { got, why } = useRead((signal) => bytes(url, TEXT_MOST, signal)), whole = got && decode(got)
  if (why) return <Said alert>{why}</Said>
  if (!got) return <Said>Reading the file…</Said>
  if (whole === null) return <Said>This kind of file cannot be shown here. Download it to open it.</Said>
  const text = (whole ?? "").replace(/^\uFEFF/, "")
  if (!text.trim()) return <Said>The file is empty.</Said>
  if (ext === "csv" || ext === "tsv") return <Table text={text} ext={ext} />
  const cut = text.length > CHARS && !PAGE.test(ext), shown = cut ? text.slice(0, CHARS) : text
  return (
    <>
      {cut ? <p className="mb-2 text-sm text-fg-3">The first 200,000 characters. Download the file for the rest.</p> : null}
      {ext === "md" || ext === "markdown" ? <Markdown text={shown} /> : <div className="md"><Block lang={ext === "log" ? "txt" : ext} text={shown} settled drawn={!cut} file path={path} onAsked={onAsked} /></div>}
    </>
  )
}

export default function FileView({ url, name, path, onAsked }: { url: string; name: string; path?: string; onAsked?(): void }) {
  const ext = extOf(name)
  return ext === "pdf" ? <Pdf url={url} /> : PICTURE.test(ext) || VIDEO.test(ext) || SOUND.test(ext) ? <Media url={url} name={name} /> : OFFICE.test(ext) ? <Office url={url} /> : <Text url={url} ext={ext} path={path} onAsked={onAsked} />
}
