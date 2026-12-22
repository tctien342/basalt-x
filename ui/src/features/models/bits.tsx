import { useLayoutEffect, useRef } from "react"
import { IconCopy } from "@tabler/icons-react"
import { cn } from "cn"

import { IconButton } from "@/components/ui/button"
import { toast } from "@/components/ui/toast"
import { createView } from "@/lib/md"

/** Also over plain http, where the clipboard API does not exist. */
async function copy(text: string): Promise<boolean> {
  try {
    if (navigator.clipboard) { await navigator.clipboard.writeText(text); return true }
    const box = document.createElement("textarea")
    box.value = text
    document.body.append(box)
    box.select()
    const ok = document.execCommand("copy")
    box.remove()
    return ok
  } catch {
    return false
  }
}

export function CopyButton({ text, label, className }: { text: string; label: string; className?: string }) {
  return (
    <IconButton label={label} size="sm" className={className} onClick={(e) => {
      e.stopPropagation()
      void copy(text).then((ok) => (ok ? toast(`Copied ${text}`) : toast("This browser did not allow copying.", { tone: "err" })))
    }}><IconCopy /></IconButton>
  )
}

const MD = cn(
  "min-w-0 break-words [&>:last-child]:mb-0 [&_p]:mb-2 [&_ul]:mb-2 [&_ul]:list-disc [&_ul]:pl-5 [&_ol]:mb-2 [&_ol]:list-decimal [&_ol]:pl-5 [&_li>p]:mb-0",
  "[&_.md-h]:mt-3 [&_.md-h]:mb-1 [&_.md-h]:font-semibold [&_a]:underline [&_a]:underline-offset-2 [&_blockquote]:border-l-2 [&_blockquote]:pl-3 [&_blockquote]:text-fg-2 [&_hr]:my-3",
  "[&_code]:font-mono [&_code]:text-sm [&_.md-ic]:rounded-sm [&_.md-ic]:bg-raised [&_.md-ic]:px-1",
  "[&_.md-code]:mb-2 [&_.md-code]:rounded-md [&_.md-code]:bg-raised [&_.md-code-hd]:flex [&_.md-code-hd]:justify-between [&_.md-code-hd]:px-3 [&_.md-code-hd]:pt-1.5 [&_.md-code-hd]:text-xs [&_.md-code-hd]:text-fg-3 [&_pre]:overflow-x-auto [&_pre]:px-3 [&_pre]:py-2",
  "[&_.md-table]:mb-2 [&_.md-table]:overflow-x-auto [&_table]:text-sm [&_th]:border-b [&_th]:py-1 [&_th]:pr-3 [&_th]:text-left [&_th]:font-medium [&_td]:border-b [&_td]:py-1 [&_td]:pr-3",
)

/** A reply or a SKILL.md as Markdown. The renderer builds DOM nodes only, never markup from the text. */
export function Markdown({ text, className }: { text: string; className?: string }) {
  const box = useRef<HTMLDivElement>(null), view = useRef<ReturnType<typeof createView> | null>(null)
  useLayoutEffect(() => { (view.current ??= createView(box.current!)).update(text) }, [text])
  return <div ref={box} className={cn(MD, className)} />
}
