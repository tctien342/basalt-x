// The messages that wait while the model works, over the field: what goes in next, and what is sent once everything is done. And the bubble of what a user said.
import { useState, type ReactNode } from "react"
import { IconArrowUp, IconCopy, IconPaperclip, IconPencil, IconX } from "@tabler/icons-react"
import { cn } from "cn"

import { Button, IconButton } from "@/components/ui/button"
import { toast } from "@/components/ui/toast"
import { copy } from "./copy"
import { fits, type Mode, type Waiting } from "./steer"
import { chat, useChat } from "./threads"

const APPLE = typeof navigator !== "undefined" && /Mac|iPhone|iPad/.test(navigator.platform)
export const KEYS: Record<Mode, string> = { next: "Enter", instant: APPLE ? "⌘ Enter" : "Ctrl Enter", queue: "Shift Enter" }
export const SENDS: Record<Mode, { title: string; about: string }> = {
  next: { title: "Send next", about: "Goes in when the text or the tool of this moment is done." },
  instant: { title: "Send now", about: "Goes into the thinking, or stops the answer and takes its place. A tool is waited for." },
  queue: { title: "Queue", about: "Waits until everything is done. One message after another." },
}

/** What the user said, at the right. */
export function Bubble({ text }: { text: string }) {
  return <p className="max-w-full rounded-lg bg-raised px-3.5 py-2 whitespace-pre-wrap [overflow-wrap:anywhere]">{text}</p>
}
/** What the user said in the middle of a reply. */
export function SaidHere({ texts }: { texts: string[] }) {
  return texts.map((t, i) => (
    <div key={i} className="group/said flex items-start justify-end gap-1 py-1.5">
      <IconButton label="Copy message" size="sm" className="mt-1.5 opacity-0 transition-opacity group-focus-within/said:opacity-100 group-hover/said:opacity-100 pointer-coarse:opacity-100" onClick={() => void copy(t)}><IconCopy /></IconButton>
      <div className="flex max-w-[80%] min-w-0"><Bubble text={t} /></div>
    </div>
  ))
}

/** Where a message is, in a few words. `tool`: one of the page's tools is at work. */
export function standing(w: Waiting, tool: boolean): string {
  if (w.state === "asked") return "Sending…"
  if (w.state === "leaving") return "Taking it back…"
  if (w.stopped) return ""
  if (w.mode === "queue") return ""
  if (w.state === "accepted") return w.at === "tool" ? "Accepted, waits for the tool" : w.mode === "instant" ? "Accepted, goes in now" : "Accepted"
  if (w.files?.length) return tool ? "Has files: goes in after the tool" : "Has files: goes in as a message of its own after this"
  if (w.plain) return tool ? "Goes in after the tool" : "Cannot go into this reply: sent after it"
  return tool ? "Waits for the tool" : "Waits"
}

function Row({ w, tool, busy, onEdit }: { w: Waiting; tool: boolean; busy: boolean; onEdit(w: Waiting): void }) {
  const [all, setAll] = useState(false), word = standing(w, tool), moves = w.state === "asked" || w.state === "leaving"
  const out = async (then: (w: Waiting) => void) => {
    const mine = chat(), got = await mine.take(w.id)
    if (got) then(got)
    else if (mine.get().waiting.some((x) => x.id === w.id)) toast("The engine did not give this message back", { tone: "err" })
  }
  const back = () => { const mine = chat(); return (got: Waiting) => toast("Message removed", { action: { label: "Undo", run: () => mine.putBack(got) } }) }
  return (
    <li className="flex items-start gap-1 py-1">
      <button type="button" aria-expanded={all} title={all ? undefined : w.text} onClick={() => setAll(!all)} className="min-w-0 flex-1 rounded-sm py-1 text-left">
        <span className={cn("block text-base [overflow-wrap:anywhere]", all ? "max-h-40 overflow-y-auto whitespace-pre-wrap" : "truncate")}>{w.text || w.files?.map((f) => f.name).join(", ")}</span>
        {word || (w.text && w.files?.length) ? <span className="flex items-center gap-1 text-sm text-fg-3">{w.files?.length ? <IconPaperclip aria-hidden="true" className="size-3.5 shrink-0" /> : null}{word || `${w.files!.length} ${w.files!.length === 1 ? "file" : "files"}`}</span> : null}
      </button>
      {!busy || (fits(w) && w.mode !== "instant") || (fits(w) && w.stopped) ? <IconButton label="Send now" size="sm" disabled={moves} onClick={() => void chat().sendNow(w.id)}><IconArrowUp /></IconButton> : null}
      <IconButton label="Back into the field" size="sm" disabled={moves} onClick={() => void out(onEdit)}><IconPencil /></IconButton>
      <IconButton label="Remove message" size="sm" disabled={moves} onClick={() => void out(back())}><IconX /></IconButton>
    </li>
  )
}

const Group = ({ title, children }: { title: string; children: ReactNode }) => (
  <section aria-label={title}><h3 className="text-sm font-medium text-fg-2">{title}</h3><ul className="divide-y divide-line">{children}</ul></section>
)

/** `onEdit`: one was taken back into the field. */
export function Stacks({ className, onEdit }: { className?: string; onEdit(w: Waiting): void }) {
  const waiting = useChat((s) => s.waiting), busy = useChat((s) => s.busy), tool = useChat((s) => !!s.live?.tool)
  const list = waiting.filter((w) => w.state !== "in"), next = list.filter((w) => w.mode !== "queue"), queue = list.filter((w) => w.mode === "queue")
  if (!list.length) return null
  const row = (w: Waiting) => <Row key={w.id} w={w} tool={tool} busy={busy} onEdit={onEdit} />
  return (
    <div role="region" aria-label="Waiting messages" className={cn("flex max-h-[30dvh] cursor-default flex-col gap-2 overflow-y-auto border-b border-line", className)}>
      {list.some((w) => w.stopped) ? <p className="flex items-center gap-3 text-sm text-fg-2"><span className="mr-auto">{list.every((w) => w.stopped) ? "Not sent. These wait for you." : "Some were not sent. They wait for you."}</span><Button size="sm" onClick={() => void chat().go()}>Send all</Button></p> : null}
      {next.length ? <Group title="Goes in next">{next.map(row)}</Group> : null}
      {queue.length ? <Group title="After everything">{queue.map(row)}</Group> : null}
    </div>
  )
}
