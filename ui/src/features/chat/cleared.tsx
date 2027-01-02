// The word over the message field when the chat's sandbox folder was cleared on the server (serve/scratch.py). It can be closed, and it goes when a tool has made a new folder.
import { useState } from "react"
import { IconAlertTriangle, IconX } from "@tabler/icons-react"

import { IconButton } from "@/components/ui/button"
import { getClosedClearings, setClosedClearings } from "@/lib/storage"
import type { Cleared } from "./folder"

const WHY: Record<Cleared["why"], string> = {
  idle: "This chat's sandbox was cleared: nothing used it for 7 days.", room: "This chat's sandbox was cleared: newer ones needed the room.",
  large: "This chat's sandbox was cleared: it had grown over its size limit.", lost: "This chat's sandbox was gone when the server started.",
}
const KEPT = 100

export function ClearedNote({ chat, cleared }: { chat: string; cleared: Cleared | null | undefined }) {
  const [closed, setClosed] = useState(getClosedClearings)
  if (!cleared || closed[chat] === cleared.at) return null
  const close = () => {
    const { [chat]: _, ...others } = getClosedClearings(), next = { ...Object.fromEntries(Object.entries(others).slice(1 - KEPT)), [chat]: cleared.at }
    setClosedClearings(next)
    setClosed(next)
  }
  return (
    <div role="status" className="arrive mb-2.5 flex items-start gap-2.5 hud hud-solid py-2 pr-2 pl-3.5 text-sm">
      <IconAlertTriangle aria-hidden="true" className="mt-1.5 size-4 shrink-0 text-warn" />
      <p className="min-w-0 flex-1 py-1 text-pretty text-fg-2"><span className="font-medium text-fg">{WHY[cleared.why] ?? "This chat's sandbox was cleared."}</span> Files you attached and files in the answers come back when a tool runs; others are gone.</p>
      <IconButton size="sm" label="Close" onClick={close}><IconX /></IconButton>
    </div>
  )
}
