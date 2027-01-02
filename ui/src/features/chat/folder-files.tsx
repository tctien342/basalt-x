// The files in the sandbox of a chat, in a window: folders, a look at a file, download and upload. Names and contents are data of a stranger: text, and a page runs only in its locked frame (page-view.tsx).
import { lazy, Suspense, useCallback, useEffect, useRef, useState } from "react"
import { IconArrowLeft, IconChevronRight, IconDownload, IconFile, IconFolder, IconUpload } from "@tabler/icons-react"
import { cn } from "cn"

import { api } from "@/api/client"
import { Button, IconButton } from "@/components/ui/button"
import { Modal } from "@/components/ui/overlay"
import { Empty, ErrorNote, Skeleton } from "@/components/ui/panel"
import { ago, int } from "@/lib/format"
import { AskToEdit } from "./ask-to-edit"
import { sizeWords } from "./attach"
import { download } from "./copy"
import { field } from "./edit"
import { DropHere } from "./files"
import { ATTACHED, linkTo, ROOT, type Entry, type Folder, type Listing, type Newest } from "./folder"
import { chat as open } from "./threads"

const FileView = lazy(() => import("./file-view"))
const ROOM = 12 << 20

/** `start`: the file that is shown first. */
export default function FolderFiles({ chat, folder, start, onChanged, onClose }: { chat: string; folder: Folder; start?: Newest; onChanged(): void; onClose(): void }) {
  const cut = start?.path.lastIndexOf("/") ?? 0, [path, setPath] = useState(start ? start.path.slice(0, cut) : ROOT), [got, setGot] = useState<Listing | null>(null), [why, setWhy] = useState(""), [file, setFile] = useState<Entry | null>(start ? { name: start.path.slice(cut + 1), dir: false, size: start.size, at: start.at } : null)
  const [sending, setSending] = useState(""), [said, setSaid] = useState<{ text: string; failed: boolean }[]>([]), [fetching, setFetching] = useState("")
  const pick = useRef<HTMLInputElement>(null), asked = useRef(false), wanted = useRef(path), top = useRef<HTMLDivElement>(null), exists = folder.exists
  const go = useCallback((to: string) => { wanted.current = to; setPath(to); setGot(null); setWhy(""); setFile(null); setSaid([]) }, [])
  const read = useCallback(async (at: string) => {
    try { const r = (await api.folder.list(chat, at)) as Listing; if (wanted.current === at) { setGot(r); setWhy("") } } catch (e) { if (wanted.current === at) { setGot(null); setWhy((e as Error).message) } }
  }, [chat])
  // also when the reply has written something meanwhile: the panel says so
  useEffect(() => { if (exists) void read(path) }, [read, path, exists, folder.files, folder.bytes])
  const room = folder.room ?? ROOM, locked = path === ATTACHED || path.startsWith(`${ATTACHED}/`)
  const upload = useCallback(async (files: File[]) => {
    const notes: { text: string; failed: boolean }[] = [], at = wanted.current
    for (const [i, f] of files.entries()) {
      setSending(files.length > 1 ? `Uploading ${i + 1} of ${files.length}…` : `Uploading ${f.name}…`)
      try {
        if (f.size > room) throw new Error(`it is larger than ${Math.round(room / (1 << 20))} MB`)
        const r = await api.folder.upload(chat, at, f)
        open().place(r.path)
        notes.push({ text: r.name === f.name ? `Uploaded ${r.name}.` : `Uploaded as ${r.name}: ${f.name} was there already.`, failed: false })
      } catch (e) { notes.push({ text: `${f.name} was not uploaded: ${(e as Error).message}.`.replace(/\.\.$/, "."), failed: true }) }
    }
    setSending("")
    setSaid(notes)
    onChanged()
    if (wanted.current === at) void read(at)
  }, [chat, onChanged, read, room])
  const save = async (e: Entry) => {
    setFetching(e.name)
    try { const at = URL.createObjectURL(await (await api.tools.storedFile(linkTo(chat, `${path}/${e.name}`))).blob()); download(e.name, at); setTimeout(() => URL.revokeObjectURL(at), 10_000) } catch (x) { setSaid([{ text: `${e.name} could not be downloaded: ${(x as Error).message}`, failed: true }]) } finally { setFetching("") }
  }
  const back = () => { const name = file?.name; setFile(null); requestAnimationFrame(() => top.current?.querySelector<HTMLElement>(`[data-name="${CSS.escape(name ?? "")}"]`)?.focus()) }
  const parts = path.split("/").slice(1), at = `${path}/${file?.name}`
  return (
    <Modal open onOpenChange={(o) => { if (!o) onClose() }} size="large" returnTo={() => (asked.current ? field() : null)}
      title={file ? <span className="[overflow-wrap:anywhere]">{file.name}</span> : "Files in the sandbox"} description={file ? sizeWords(file.size) : "What the tools of this chat see in their folder. What you upload the model hears of with your next message."}
      footer={file ? <><Button variant="ghost" className="mr-auto" onClick={back}><IconArrowLeft />Back</Button><AskToEdit shown={{ name: file.name, path: at, inFolder: true }} onAsked={() => { asked.current = true; onClose() }} /><Button disabled={!!fetching} onClick={() => void save(file)}><IconDownload />Download</Button></>
        : <Button variant="primary" disabled={!!sending || locked} onClick={() => pick.current?.click()}><IconUpload />{sending || "Upload"}</Button>}>
      <input ref={pick} type="file" multiple hidden aria-hidden="true" tabIndex={-1} onChange={(e) => { void upload([...(e.target.files ?? [])]); e.target.value = "" }} />
      {said.length ? <div role="status" className="mb-3 grid gap-1 text-sm">{said.map((s, i) => <p key={i} className={cn("[overflow-wrap:anywhere]", s.failed ? "text-err" : "text-fg-2")}>{s.text}</p>)}</div> : null}
      {file ? (
        <Suspense fallback={<p role="status" className="grid min-h-40 place-items-center text-base text-fg-3">Reading the file…</p>}><FileView url={linkTo(chat, at)} name={file.name} path={at} onAsked={onClose} /></Suspense>
      ) : (
        <div ref={top} className="relative min-h-60">
          <nav aria-label="Folder" className="mb-2 flex flex-wrap items-center text-sm text-fg-3">
            {parts.map((p, i) => {
              const here = i === parts.length - 1
              return <span key={i} className="flex min-w-0 items-center">{i ? <IconChevronRight aria-hidden="true" className="size-4 shrink-0" /> : null}<button type="button" aria-current={here ? "location" : undefined} disabled={here} onClick={() => go(`/${parts.slice(0, i + 1).join("/")}`)} className={cn("min-h-7.5 max-w-60 truncate rounded-sm px-1.5", here ? "text-fg" : "underline underline-offset-3 hover:text-fg")}>{p}</button></span>
            })}
          </nav>
          {why ? <ErrorNote action={<Button size="sm" onClick={() => (path === ROOT ? void read(path) : go(ROOT))}>{path === ROOT ? "Try again" : "To the first folder"}</Button>}>{why}</ErrorNote>
            : exists && !got ? <div aria-busy="true" className="grid gap-2">{[0, 1, 2].map((i) => <Skeleton key={i} className="h-10" />)}</div>
            : !got?.entries.length ? <Empty icon={<IconFolder />} title={exists ? "No files here" : "There is no sandbox yet"}>{locked ? "Files of your messages go here by themselves." : exists ? "Drop files here, or press Upload." : "It is made by the first tool that needs it, or by your first upload."}</Empty> : (
              <ul aria-label="Files" className="divide-y divide-line">
                {got.entries.map((e) => (
                  <li key={`${e.dir} ${e.name}`} className="flex items-center gap-2">
                    <button type="button" data-name={e.name} onClick={() => { if (e.dir) go(`${path}/${e.name}`); else { setSaid([]); setFile(e) } }} className="flex min-h-11 min-w-0 flex-1 items-center gap-2.5 rounded-sm px-1.5 text-left transition-colors hover:bg-hover">
                      {e.dir ? <IconFolder aria-hidden="true" className="size-4.5 shrink-0 text-fg-2" /> : <IconFile aria-hidden="true" className="size-4.5 shrink-0 text-fg-3" />}
                      <span className="min-w-0 flex-1 truncate" title={e.name}><span className="sr-only">{e.dir ? "Folder " : ""}</span>{e.name}</span>
                      <span className="num w-20 shrink-0 text-right text-sm text-fg-3">{e.dir ? "" : sizeWords(e.size)}</span>
                      <span className="num w-24 shrink-0 text-right text-sm text-fg-3 max-sm:hidden">{ago(e.at)}</span>
                    </button>
                    {e.dir ? <span aria-hidden="true" className="w-7.5" /> : <IconButton size="sm" label={`Download ${e.name}`} disabled={!!fetching} onClick={() => void save(e)}><IconDownload /></IconButton>}
                  </li>
                ))}
              </ul>
            )}
          {got?.left_out ? <p className="mt-2 text-sm text-fg-3">{int(got.left_out)} more are not listed: hidden files, links, or too many for this list.</p> : null}
          {locked ? null : <DropHere take={upload} />}
        </div>
      )}
    </Modal>
  )
}
