// "Add alias": one more for the comparison on the page, asked as the others were. Its answers stay.
import { useState, type ReactNode } from "react"
import { IconArrowLeft } from "@tabler/icons-react"

import { ApiError } from "@/api/client"
import { Avatar } from "@/components/avatar"
import { Button } from "@/components/ui/button"
import { words } from "@/components/ui/failure"
import { baseOf, modelLooks } from "@/features/chat/store"
import { Pop } from "@/features/chat/send-while"
import { lookOf } from "@/lib/avatar"
import { aliasName } from "@/lib/format"
import { AliasList, Levels } from "./choices"
import { MOST, type Pick, type Run } from "./domain"
import { compare, useCompare } from "./store"

export function AddAlias({ run, trigger }: { run: Run; trigger: ReactNode }) {
  const [open, setOpen] = useState(false)
  return <Pop open={open} onOpenChange={setOpen} className="max-h-[min(30rem,var(--radix-popover-content-available-height))] w-80 overflow-y-auto p-1" trigger={trigger}>{open ? <Choose run={run} onDone={() => setOpen(false)} /> : null}</Pop>
}

function Choose({ run, onDone }: { run: Run; onDone(): void }) {
  const models = useCompare((s) => s.models), noModels = useCompare((s) => s.noModels), [pick, setPick] = useState<Pick | null>(null), [fault, setFault] = useState(""), [busy, setBusy] = useState(false)
  if (!pick && run.columns.length >= MOST) return <p className="p-2.5 text-sm text-pretty text-fg-2">{MOST} aliases are the most one comparison takes. “Edit as new” makes another one with the same prompt.</p>
  if (!models?.length) return <p className="p-2.5 text-sm text-pretty text-fg-2">{noModels ? `The list of aliases did not come: ${noModels}` : "The list of aliases is not here yet."}</p>
  if (!pick) return (
    <>
      <p className="px-2 pt-1.5 pb-1.5 text-sm text-pretty text-fg-3">It gets the same prompt{run.files.length ? " and files" : ""}. The answers here stay.</p>
      {/* with hidden names it is not told who is in it */}
      <AliasList there={run.hidden ? [] : run.columns.map((c) => c.model)} onPick={(model) => setPick({ model, effort: "" })} />
    </>
  )
  const model = models.find((m) => m.id === pick.model), name = aliasName(pick.model, baseOf(models))
  const add = async () => {
    setBusy(true); setFault("")
    try { await compare.extend([pick]); onDone() }
    catch (e) { setFault(e instanceof ApiError && e.status === 404 ? "This server cannot do that yet. A newer one can." : words(e)) }
    finally { setBusy(false) }
  }
  return (
    <>
      <div className="flex items-center gap-2 px-2 py-1.5"><Avatar look={lookOf(modelLooks(models), pick.model)} size={28} /><span className="min-w-0 flex-1 truncate font-medium" title={pick.model}>{name}</span><Button size="sm" variant="ghost" onClick={() => { setPick(null); setFault("") }}><IconArrowLeft />Another</Button></div>
      <Levels model={model} value={pick.effort} name={name} onChange={(effort) => setPick({ ...pick, effort })} />
      <div className="grid gap-2 px-2.5 pt-2 pb-1.5 text-sm text-pretty text-fg-3">
        {run.way === "measured" ? <p>Its speed is measured as the others’ was: it waits until the engine is free.</p> : null}
        {run.hidden ? <p>The columns are mixed when it comes, and once more when it is done, so that none of them shows who it is.</p> : null}
        {fault ? <p role="alert" className="text-err">{fault}</p> : null}
        <Button variant="primary" disabled={busy} aria-busy={busy} onClick={() => void add()}>{run.times > 1 ? `Add it, ${run.times} answers` : "Add it"}</Button>
      </div>
    </>
  )
}
