import { useLayoutEffect, useRef, useState } from "react"
import { IconCopy } from "@tabler/icons-react"
import { cn } from "cn"

import { api } from "@/api/client"
import { Button, IconButton } from "@/components/ui/button"
import { Modal } from "@/components/ui/overlay"
import { toast } from "@/components/ui/toast"
import { createView } from "@/lib/md"
import { errorText, liveOffers, type Adapter, type AliasRow } from "./domain"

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

/** `what`: what the message calls it, for a text that is too long to be named by itself. */
export function CopyButton({ text, label, what = text, className }: { text: string; label: string; what?: string; className?: string }) {
  return (
    <IconButton label={label} size="sm" className={className} onClick={(e) => {
      e.stopPropagation()
      void copy(text).then((ok) => (ok ? toast(`Copied ${what}`) : toast("This browser did not allow copying.", { tone: "err" })))
    }}><IconCopy /></IconButton>
  )
}

/** The owner's judgement of adapters (and of `aliases` with them), saved at once, with Undo. */
export async function setStatus(ids: string[], status: "testing" | "live", onChange: () => void, aliases: string[] = []): Promise<void> {
  const put = async (to: "testing" | "live") => {
    try {
      for (const id of ids) await api.lora.adapter(id, "set", { status: to })
      for (const name of aliases) await api.lora.updateAlias(name, { status: to })
    } finally { onChange() }
  }
  try {
    await put(status)
    const also = aliases.length ? `, with ${aliases.length === 1 ? "alias" : "aliases"} ${aliases.join(", ")}` : ""
    toast(`${ids.join(", ")} ${ids.length === 1 ? "is" : "are"} now ${status === "live" ? "live" : "testing"}${also}`,
      { action: { label: "Undo", run: () => void put(status === "live" ? "testing" : "live").catch((e) => toast(`Undo failed: ${errorText(e)}`, { tone: "err" })) } })
  } catch (e) {
    toast(`Could not change the status: ${errorText(e)}`, { tone: "err" })
  }
}

/** `mark` saves a status at once, except that going live with a testing alias of one's own is one question: the alias would
 *  otherwise stay hidden without a word. `dialog` is that question, to be rendered. */
export function useMarkLive(aliases: readonly AliasRow[] | undefined, adapters: readonly Adapter[] | undefined, onChange: () => void) {
  const [ask, setAsk] = useState<{ ids: string[]; names: string[]; picked: string[] } | null>(null)
  const mark = (ids: string[], status: "testing" | "live") => {
    const offers = status === "live" ? liveOffers(ids, aliases, adapters) : null
    if (offers?.names.length) setAsk({ ids, ...offers })
    else void setStatus(ids, status, onChange)
  }
  const dialog = ask ? (
    <Modal open onOpenChange={(o) => { if (!o) setAsk(null) }} title={`Mark ${ask.ids.join(", ")} live`}
      description={`${ask.names.length === 1 ? "An alias of its own is" : "Aliases of its own are"} still testing: served, but left out of the model list.`}
      footer={<><Button onClick={() => setAsk(null)}>Cancel</Button><Button variant="primary" onClick={() => { setAsk(null); void setStatus(ask.ids, "live", onChange, ask.picked) }}>Mark live</Button></>}>
      {ask.names.map((name) => (
        <label key={name} className="flex items-start gap-2 py-1.5 text-sm">
          <input type="checkbox" className="mt-1 size-4 shrink-0 accent-fg" checked={ask.picked.includes(name)}
            onChange={(e) => setAsk({ ...ask, picked: e.target.checked ? [...ask.picked, name] : ask.picked.filter((x) => x !== name) })} />
          <span className="[overflow-wrap:anywhere]">Also make alias <code className="font-mono">{name}</code> live</span>
        </label>
      ))}
    </Modal>
  ) : null
  return { mark, dialog }
}

/** Offered where an alias is live and adapters of it are still marked testing. */
export function StillTesting({ ids, aliases, adapters, onChange, className }: {
  ids: string[]; aliases: readonly AliasRow[] | undefined; adapters: readonly Adapter[] | undefined; onChange(): void; className?: string
}) {
  const live = useMarkLive(aliases, adapters, onChange)
  if (!ids.length) return null
  return (
    <div className={cn("flex flex-wrap items-center gap-x-3 gap-y-1.5 text-sm", className)}>
      <p className="text-warn [overflow-wrap:anywhere]">{ids.join(", ")} {ids.length === 1 ? "is" : "are"} still marked testing, so the chat assistant calls {ids.length === 1 ? "it" : "them"} unproven.</p>
      <Button size="sm" onClick={() => live.mark(ids, "live")}>Mark {ids.length === 1 ? ids[0] : "them"} live</Button>
      {live.dialog}
    </div>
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

/** A long text in a list: two lines, and a press shows the rest. */
export function Clamp({ children }: { children: string }) {
  const ref = useRef<HTMLParagraphElement>(null), [open, setOpen] = useState(false), [cut, setCut] = useState(false)
  useLayoutEffect(() => {
    const el = ref.current!, look = () => setCut((was) => (el.dataset.open ? was : el.scrollHeight > el.clientHeight + 1))
    look()
    const size = new ResizeObserver(look)
    size.observe(el)
    return () => size.disconnect()
  }, [children])
  return (
    <div className="flex max-w-3xl flex-wrap items-end gap-x-2 text-sm text-fg-2">
      <p ref={ref} data-open={open || undefined} className={cn("min-w-0 flex-1 text-pretty [overflow-wrap:anywhere]", !open && "line-clamp-2")}>{children}</p>
      {cut ? <button type="button" aria-expanded={open} onClick={() => setOpen(!open)} className="rounded-sm text-fg-3 underline-offset-3 hover:text-fg hover:underline">{open ? "Less" : "More"}</button> : null}
    </div>
  )
}
