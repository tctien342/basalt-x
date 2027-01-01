// "Mend": one try more for a page or drawing that is over, asked for by hand. The reader sees what its alias will be told, and may change it.
import { useEffect, useMemo, useState, useSyncExternalStore, type FormEvent } from "react"
import { IconTool } from "@tabler/icons-react"
import { cn } from "cn"

import { ApiError } from "@/api/client"
import { Button } from "@/components/ui/button"
import { words } from "@/components/ui/failure"
import { Field, Textarea } from "@/components/ui/fields"
import { Pop } from "@/features/chat/send-while"
import { codeOf, isOver, reportOf, SAID_MAX, withFile, type Kind, type Side } from "./domain"
import { trouble } from "./pictures"

export function Mend({ side, kind, hidden, onMend }: { side: Side; kind: Kind; hidden: boolean; /** Throws why it cannot be. */ onMend(said: string): Promise<void> }) {
  const over = isOver(side.state), file = over ? withFile(side) : null, code = useMemo(() => (file ? codeOf(file.text, kind, false) : ""), [file?.text, kind])
  const here = useSyncExternalStore(trouble.subscribe, () => (code ? trouble.at(code) : undefined)), check = file?.text === side.text ? side.check : side.earlier.at(-1)?.check ?? null
  const found = useMemo(() => reportOf(check, here, code), [check, here, code]), [open, setOpen] = useState(false), [said, setSaid] = useState(""), [fault, setFault] = useState(""), [busy, setBusy] = useState(false), n = side.earlier.length + 1
  useEffect(() => { if (open) { setSaid(found); setFault("") } }, [open])          // what is found while it is open does not take away what was typed
  if (!file?.text.trim()) return null
  const send = async (e: FormEvent) => {
    e.preventDefault()
    if (!said.trim() || busy) return
    setBusy(true); setFault("")
    try { await onMend(said.trim()); setOpen(false) }
    catch (x) { setFault(x instanceof ApiError && x.status === 404 ? "This server cannot do that yet. A newer one can." : hidden && x instanceof ApiError && x.status === 409 ? "It cannot be asked now. Why is said with the names." : words(x)) }
    finally { setBusy(false) }
  }
  return (
    <Pop open={open} onOpenChange={setOpen} className="w-104 p-3.5" trigger={<Button size="sm" variant={found ? "secondary" : "ghost"} className={cn(found && "text-warn")}><IconTool />Mend</Button>}>
      <form onSubmit={(e) => void send(e)} className="grid gap-3">
        <Field label="What is wrong" error={fault} hint={`${found ? "This is all its alias is told. Change it, or add a sentence." : "Nothing was found. Say in a sentence what is wrong: that is all its alias is told."} It goes on from the file that is there, and this one stays to be looked at.`}>
          {(c) => <Textarea {...c} autoFocus rows={found ? 9 : 4} maxLength={SAID_MAX} value={said} onChange={(e) => setSaid(e.target.value)} className={cn(found && "font-mono text-xs")} />}
        </Field>
        <div className="flex items-center justify-between gap-2"><span className="num text-sm text-fg-3">It is retry {n}</span><Button type="submit" variant="primary" disabled={busy || !said.trim()}>Mend it</Button></div>
      </form>
    </Pop>
  )
}
