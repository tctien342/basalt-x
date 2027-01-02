// The button "Ask to edit" of a file that the chat shows (edit.ts says what it does).
import { useState } from "react"
import { IconPencil } from "@tabler/icons-react"

import { Button } from "@/components/ui/button"
import { askToEdit, canEdit, type Shown } from "./edit"
import { chat, useChat } from "./threads"

/** Not there for a model that cannot edit files. `slim`: in the head of a block, where a narrow one shows the pencil alone (it needs `@container` around it). `onAsked`: the file is in the field;
 *  a window closes then, and gives the focus to `field()` (`returnTo` of Modal). */
export function AskToEdit({ shown, slim = false, onAsked }: { shown: Shown; slim?: boolean; onAsked?(): void }) {
  const can = useChat(canEdit), [busy, setBusy] = useState(false)
  if (!can) return null
  const ask = async () => {
    setBusy(true)
    const done = await askToEdit(chat(), shown)
    setBusy(false)
    if (done) onAsked?.()
  }
  return (
    <Button {...(slim ? { size: "sm", variant: "ghost", className: "@max-md:w-7.5 @max-md:px-0" } : {})} aria-label="Ask to edit" title="Puts it into the chat's folder, for you to say what to change" disabled={busy} onClick={() => void ask()}>
      <IconPencil /><span className={slim ? "@max-md:hidden" : undefined}>Ask to edit</span>
    </Button>
  )
}
