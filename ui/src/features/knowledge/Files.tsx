import { IconUpload, IconX } from "@tabler/icons-react"
import { cn } from "cn"

import { api } from "@/api/client"
import { IconButton } from "@/components/ui/button"
import { toast } from "@/components/ui/toast"
import { errorText } from "@/features/models/domain"
import { bytes } from "@/lib/format"
import { count } from "./domain"

/** One after another; a file the server refuses is named and the others still go. */
export async function sendFiles(id: string, files: File[]): Promise<void> {
  let sent = 0
  for (const f of files) {
    try { await api.knowledge.upload(id, f); sent++ } catch (e) { toast(`${f.name}: ${errorText(e)}`, { tone: "err" }) }
  }
  if (sent) toast(`Added ${count(sent, "file")}`)
}

export function FilePicker({ accepted, files, onChange, disabled }: { accepted: string[]; files: File[]; onChange(files: File[]): void; disabled?: boolean }) {
  // the same name again is the newer file
  const add = (list: FileList | null) => { const more = [...(list ?? [])]; onChange([...files.filter((f) => !more.some((m) => m.name === f.name)), ...more]) }
  return (
    <div className="flex flex-col gap-2">
      <label onDragOver={(e) => e.preventDefault()} onDrop={(e) => { e.preventDefault(); if (!disabled) add(e.dataTransfer.files) }}
        className={cn("flex cursor-pointer flex-col items-center gap-1 rounded-md border border-dashed border-line-strong px-4 py-6 text-center hover:bg-hover has-[:focus-visible]:outline-2 has-[:focus-visible]:outline-offset-2 has-[:focus-visible]:outline-ember", disabled && "opacity-60")}>
        <IconUpload aria-hidden="true" className="size-6 text-fg-3" />
        <span className="font-medium">Drop files here, or choose them</span>
        <span className="text-sm text-fg-3">{accepted.join(", ")}</span>
        <input type="file" multiple aria-label="Files" className="sr-only" accept={accepted.join(",")} disabled={disabled} onChange={(e) => { add(e.target.files); e.target.value = "" }} />
      </label>
      {files.length ? (
        <ul aria-label="Chosen files" className="divide-y divide-line">
          {files.map((f) => (
            <li key={f.name} className="flex items-center gap-2 py-1 text-sm">
              <span className="min-w-0 flex-1 [overflow-wrap:anywhere]">{f.name}</span><span className="num text-fg-3">{bytes(f.size)}</span>
              <IconButton label={`Leave out ${f.name}`} size="sm" disabled={disabled} onClick={() => onChange(files.filter((x) => x !== f))}><IconX /></IconButton>
            </li>
          ))}
        </ul>
      ) : null}
    </div>
  )
}
