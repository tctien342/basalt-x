// Files of a question: as chips while it is written, in the message afterwards, and one of them opened, as is one that a reply hands over.
import { lazy, Suspense, useEffect, useLayoutEffect, useRef, useState } from "react"
import { IconChevronLeft, IconChevronRight, IconDownload, IconFileText, IconFileTypePdf, IconFileTypeXls, IconPaperclip, IconPresentation, IconX } from "@tabler/icons-react"
import { cn } from "cn"

import { Button, IconButton } from "@/components/ui/button"
import { Modal } from "@/components/ui/overlay"
import { Sideways } from "@/components/ui/sideways"
import { lazyPicture } from "@/lib/picture"
import { asideOf, extOf, isPicture, isText, sizeWords, textOf, type Attachment } from "./attach"
import { download } from "./copy"
import { AskToEdit } from "./ask-to-edit"
import { field } from "./edit"
import { chat } from "./threads"

const FileView = lazy(() => import("./file-view"))

const icon = (a: Attachment) => { const e = extOf(a.name); return e === "pdf" ? <IconFileTypePdf /> : e === "xlsx" || e === "csv" ? <IconFileTypeXls /> : e === "pptx" ? <IconPresentation /> : <IconFileText /> }

/** One file in a window over the page. `among`: the pictures it stands with, which the arrows go through. `stored`: it lies in the file storage and is read now (file-view.tsx). `path` of a file: where the model has it. `edits`: it stands in a reply of the open chat, which can be asked to change it. */
export function Opened({ file, among = [], stored = false, edits = false, onGo, onClose }: { file: (Attachment & { path?: string }) | null; among?: Attachment[]; stored?: boolean; edits?: boolean; onGo?(to: Attachment): void; onClose(): void }) {
  const [kept, setKept] = useState(file), at = kept ? among.indexOf(kept) : -1, many = at >= 0 && among.length > 1
  const asked = useRef(false)
  const go = (by: number) => onGo?.(among[(at + by + among.length) % among.length])
  useEffect(() => {
    if (!file || !many) return
    const key = (e: KeyboardEvent) => { if (e.key === "ArrowLeft" || e.key === "ArrowRight") { e.preventDefault(); go(e.key === "ArrowLeft" ? -1 : 1) } }
    window.addEventListener("keydown", key)
    return () => window.removeEventListener("keydown", key)
  })
  useEffect(() => { if (file) asked.current = false }, [file])
  if (file && file !== kept) setKept(file)          // it stays while the window closes
  return (
    <Modal open={!!file} onOpenChange={(o) => { if (!o) onClose() }} title={<span className="[overflow-wrap:anywhere]">{kept?.name}</span>} description={[many ? `${at + 1} of ${among.length}` : "", kept?.size ? sizeWords(kept.size) : ""].filter(Boolean).join(", ")} size="large" returnTo={() => (asked.current ? field() : null)}
      footer={kept ? <>{edits && (stored || kept.path) ? <AskToEdit shown={{ name: kept.name, url: kept.url, path: kept.path }} onAsked={() => { asked.current = true; onClose() }} /> : null}{many ? <Button variant="ghost" onClick={() => among.forEach((a, i) => setTimeout(() => download(a.name, a.url), i * 300))}>Download all {among.length}</Button> : null}<Button onClick={() => download(kept.name, kept.url)}><IconDownload />Download</Button></> : null}>
      {!kept ? null : stored ? (
        <Suspense fallback={<p role="status" className="grid min-h-40 place-items-center text-base text-fg-3">Reading the file…</p>}><FileView url={kept.url} name={kept.name} path={kept.path} onAsked={onClose} /></Suspense>
      ) : isPicture(kept) ? (
        <div className="relative">
          <img src={kept.url} alt={kept.name} referrerPolicy="no-referrer" className={cn("mx-auto max-w-full rounded-md object-contain", many ? "h-[65dvh]" : "max-h-[65dvh]")} />
          {many ? (
            <>
              <IconButton label="Previous picture" className="absolute top-1/2 left-0 -translate-y-1/2 rounded-full border border-line-strong bg-surface" onClick={() => go(-1)}><IconChevronLeft /></IconButton>
              <IconButton label="Next picture" className="absolute top-1/2 right-0 -translate-y-1/2 rounded-full border border-line-strong bg-surface" onClick={() => go(1)}><IconChevronRight /></IconButton>
            </>
          ) : null}
        </div>
      ) : (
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
  const list = (
    <>
      {files.map((a, i) => (
        <li key={i} data-on={small && i === files.length - 1 ? "" : undefined} className={cn("group/file relative flex max-w-full min-w-0", small && "arrive")}>
          {isPicture(a) && a.url ? (
            <>
              <button type="button" aria-label={`Open ${a.name}`} title={a.name} onClick={() => show(a)} className="overflow-hidden rounded-md border border-line-strong transition-colors hover:border-fg-3">
                <Picture url={a.url} className={small ? "size-14 object-cover" : "max-h-56 max-w-full object-contain not-[[src]]:size-40"} />
              </button>
              {small ? null : <IconButton label={`Download ${a.name}`} size="sm" variant="secondary" className="absolute top-1.5 right-1.5 size-8! opacity-0 transition-opacity group-focus-within/file:opacity-100 group-hover/file:opacity-100 pointer-coarse:size-9! pointer-coarse:opacity-100" onClick={() => download(a.name, a.url)}><IconDownload /></IconButton>}
            </>
          ) : isPicture(a) && a.later ? (
            <div role="img" aria-label={`${a.name}, loading`} className="size-40 rounded-md border border-line-strong bg-raised" />
          ) : (
            <button type="button" disabled={!a.url} aria-label={`${isText(a) ? "Open" : "Download"} ${a.name}`} onClick={() => show(a)}
              className={cn("flex min-w-0 items-center gap-2.5 rounded-md border border-line-strong bg-surface px-3 text-left transition-colors hover:border-fg-3 [&>svg]:size-5 [&>svg]:shrink-0 [&>svg]:text-fg-3", small ? "h-14 max-w-60 pr-8" : "min-h-12 max-w-72 py-1.5", !asideOf(a) && "disabled:opacity-60")}>
              {icon(a)}<span className="min-w-0"><span className="block truncate text-sm font-medium" title={asideOf(a) ?? a.name}>{a.edit ? `@${a.name}` : a.fix?.path ?? a.name}</span><span className="num block truncate text-xs text-fg-3" title={a.fix?.why}>{a.edit ? "File to edit" : a.fix ? a.fix.why : a.url || a.later ? sizeWords(a.size) : "Not kept"}</span></span>
            </button>
          )}
          {onRemove ? <IconButton label={`Remove ${a.name}`} size="sm" className="absolute -top-2 -right-2 size-6! rounded-full border border-line-strong bg-surface [&_svg]:size-3.5" onClick={() => onRemove(i)}><IconX /></IconButton> : null}
        </li>
      ))}
      {reading ? <li role="status" className="grid h-14 place-items-center rounded-md border border-dashed border-line-strong px-4 text-sm text-fg-3">{reading === 1 ? "Reading a file…" : `Reading ${reading} files…`}</li> : null}
    </>
  )
  return (
    <>
      {/* those that are being chosen on one line, the last one in sight, with room for the crosses at their corners */}
      {small ? <div className={className}><Sideways className="-mt-2" at={files.at(-1)?.name}><ul aria-label="Files that go with it" className="flex items-end gap-2 pt-2 pr-2">{list}</ul></Sideways></div>
        : <ul aria-label="Files" className={cn("flex flex-wrap items-end gap-2", className)}>{list}</ul>}
      <Opened file={open} among={open && isPicture(open) ? files.filter((a) => isPicture(a) && a.url) : []} onGo={setOpen} onClose={() => setOpen(null)} />
    </>
  )
}

type Take = (files: File[]) => void
const toChat: Take = (files) => void chat().attach(files)
/** The button that picks files. */
export function Attach({ take = toChat }: { take?: Take }) {
  const pick = useRef<HTMLInputElement>(null)
  return (
    <>
      <IconButton label={"Attach files\nPictures, PDF, Word, Excel, PowerPoint, text and code. You can also drop or paste them."} aria-label="Attach files" size="sm" onClick={() => pick.current?.click()}><IconPaperclip /></IconButton>
      <input ref={pick} type="file" multiple hidden aria-hidden="true" tabIndex={-1} onChange={(e) => { take([...(e.target.files ?? [])]); e.target.value = "" }} />
    </>
  )
}

/** Takes files that are dropped anywhere on the box around it. */
export function DropHere({ take = toChat }: { take?: Take }) {
  const at = useRef<HTMLDivElement>(null), [over, setOver] = useState(false)
  useEffect(() => {
    const box = at.current!.parentElement!
    let depth = 0
    const files = (e: DragEvent) => !!e.dataTransfer?.types.includes("Files")
    const on: [string, (e: DragEvent) => void][] = [
      ["dragenter", (e) => { if (files(e)) { e.preventDefault(); depth++; setOver(true) } }],
      ["dragover", (e) => { if (files(e)) e.preventDefault() }],
      ["dragleave", (e) => { if (files(e) && --depth <= 0) { depth = 0; setOver(false) } }],
      ["drop", (e) => { if (!files(e)) return; e.preventDefault(); depth = 0; setOver(false); take([...e.dataTransfer!.files]) }],
    ]
    for (const [k, f] of on) box.addEventListener(k, f as EventListener)
    return () => { for (const [k, f] of on) box.removeEventListener(k, f as EventListener) }
  }, [take])
  return (
    <div ref={at} aria-hidden={!over} className={cn("pointer-events-none absolute inset-0 z-20 grid place-items-center rounded-md border-2 border-dashed border-ember bg-bg/85 transition-opacity", over ? "opacity-100" : "opacity-0")}>
      <p className="flex items-center gap-2.5 text-lg font-medium"><IconPaperclip aria-hidden="true" className="size-5 text-ember" />Drop to attach</p>
    </div>
  )
}
