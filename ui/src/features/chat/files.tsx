// Files of a question: as chips while it is written, in the message afterwards, and one of them opened.
import { useEffect, useLayoutEffect, useRef, useState } from "react"
import { IconDownload, IconFileText, IconFileTypePdf, IconFileTypeXls, IconPaperclip, IconPresentation, IconX } from "@tabler/icons-react"
import { cn } from "cn"

import { Button, IconButton } from "@/components/ui/button"
import { Modal } from "@/components/ui/overlay"
import { lazyPicture } from "@/lib/picture"
import { extOf, isPicture, isText, sizeWords, textOf, type Attachment } from "./attach"
import { download } from "./copy"
import { chat } from "./threads"

const icon = (a: Attachment) => { const e = extOf(a.name); return e === "pdf" ? <IconFileTypePdf /> : e === "xlsx" || e === "csv" ? <IconFileTypeXls /> : e === "pptx" ? <IconPresentation /> : <IconFileText /> }

/** One file in a window over the page. */
export function Opened({ file, onClose }: { file: Attachment | null; onClose(): void }) {
  const [kept, setKept] = useState(file)
  if (file && file !== kept) setKept(file)          // it stays while the window closes
  return (
    <Modal open={!!file} onOpenChange={(o) => { if (!o) onClose() }} title={<span className="[overflow-wrap:anywhere]">{kept?.name}</span>} description={kept?.size ? sizeWords(kept.size) : ""} className="max-w-[min(64rem,calc(100vw-2rem))]"
      footer={kept ? <Button onClick={() => download(kept.name, kept.url)}><IconDownload />Download</Button> : null}>
      {!kept ? null : isPicture(kept) ? <img src={kept.url} alt={kept.name} className="mx-auto max-h-[65dvh] max-w-full rounded-md object-contain" /> : (
        <pre tabIndex={0} className="max-h-[65dvh] overflow-auto rounded-md bg-raised px-3 py-2 font-mono text-xs whitespace-pre-wrap [overflow-wrap:anywhere]">{textOf(kept).slice(0, 200_000)}</pre>
      )}
    </Modal>
  )
}

function Picture({ url, className }: { url: string; className: string }) {
  const img = useRef<HTMLImageElement>(null)
  useLayoutEffect(() => lazyPicture(img.current!, url), [url])
  return <img ref={img} alt="" className={className} />
}

/** `onRemove`: they are still being chosen. */
export function Files({ files, reading = 0, onRemove, className }: { files: Attachment[]; reading?: number; onRemove?(i: number): void; className?: string }) {
  const [open, setOpen] = useState<Attachment | null>(null), small = !!onRemove
  if (!files.length && !reading) return null
  const show = (a: Attachment) => (isPicture(a) || isText(a) ? setOpen(a) : download(a.name, a.url))
  return (
    <>
      <ul aria-label={small ? "Files that go with it" : "Files"} className={cn("flex flex-wrap items-end gap-2", className)}>
        {files.map((a, i) => (
          <li key={i} className={cn("relative flex max-w-full min-w-0", small && "arrive")}>
            {isPicture(a) && a.url ? (
              <button type="button" aria-label={`Open ${a.name}`} title={a.name} onClick={() => show(a)} className="overflow-hidden rounded-md border border-line-strong transition-colors hover:border-fg-3">
                <Picture url={a.url} className={small ? "size-14 object-cover" : "max-h-56 max-w-full object-contain not-[[src]]:size-40"} />
              </button>
            ) : (
              <button type="button" disabled={!a.url} aria-label={`${isText(a) ? "Open" : "Download"} ${a.name}`} onClick={() => show(a)}
                className={cn("flex min-w-0 items-center gap-2.5 rounded-md border border-line-strong bg-surface px-3 text-left transition-colors hover:border-fg-3 disabled:opacity-60 [&>svg]:size-5 [&>svg]:shrink-0 [&>svg]:text-fg-3", small ? "h-14 max-w-60 pr-8" : "min-h-12 max-w-72 py-1.5")}>
                {icon(a)}<span className="min-w-0"><span className="block truncate text-sm font-medium" title={a.name}>{a.name}</span><span className="num block text-xs text-fg-3">{a.url ? sizeWords(a.size) : "Not kept"}</span></span>
              </button>
            )}
            {onRemove ? <IconButton label={`Remove ${a.name}`} size="sm" className="absolute -top-2 -right-2 size-6! rounded-full border border-line-strong bg-surface [&_svg]:size-3.5" onClick={() => onRemove(i)}><IconX /></IconButton> : null}
          </li>
        ))}
        {reading ? <li role="status" className="grid h-14 place-items-center rounded-md border border-dashed border-line-strong px-4 text-sm text-fg-3">{reading === 1 ? "Reading a file…" : `Reading ${reading} files…`}</li> : null}
      </ul>
      <Opened file={open} onClose={() => setOpen(null)} />
    </>
  )
}

/** The button that picks files. */
export function Attach() {
  const pick = useRef<HTMLInputElement>(null)
  return (
    <>
      <IconButton label={"Attach files\nPictures, PDF, Word, Excel, PowerPoint, text and code. You can also drop or paste them."} aria-label="Attach files" size="sm" onClick={() => pick.current?.click()}><IconPaperclip /></IconButton>
      <input ref={pick} type="file" multiple hidden aria-hidden="true" tabIndex={-1} onChange={(e) => { void chat().attach([...(e.target.files ?? [])]); e.target.value = "" }} />
    </>
  )
}

/** Takes files that are dropped anywhere on the box around it. */
export function DropHere() {
  const at = useRef<HTMLDivElement>(null), [over, setOver] = useState(false)
  useEffect(() => {
    const box = at.current!.parentElement!
    let depth = 0
    const files = (e: DragEvent) => !!e.dataTransfer?.types.includes("Files")
    const on: [string, (e: DragEvent) => void][] = [
      ["dragenter", (e) => { if (files(e)) { e.preventDefault(); depth++; setOver(true) } }],
      ["dragover", (e) => { if (files(e)) e.preventDefault() }],
      ["dragleave", (e) => { if (files(e) && --depth <= 0) { depth = 0; setOver(false) } }],
      ["drop", (e) => { if (!files(e)) return; e.preventDefault(); depth = 0; setOver(false); void chat().attach([...e.dataTransfer!.files]) }],
    ]
    for (const [k, f] of on) box.addEventListener(k, f as EventListener)
    return () => { for (const [k, f] of on) box.removeEventListener(k, f as EventListener) }
  }, [])
  return (
    <div ref={at} aria-hidden={!over} className={cn("pointer-events-none absolute inset-0 z-20 grid place-items-center rounded-md border-2 border-dashed border-ember bg-bg/85 transition-opacity", over ? "opacity-100" : "opacity-0")}>
      <p className="flex items-center gap-2.5 text-lg font-medium"><IconPaperclip aria-hidden="true" className="size-5 text-ember" />Drop to attach</p>
    </div>
  )
}
