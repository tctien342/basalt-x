/** Which client asked, in the head of a reader. One that says only its library is said to come from somewhere, and can be named: all that comes from there with that library then has the name. */
import { useState } from "react"

import { api } from "@/api/client"
import type { Origin, Who } from "@/api/types"
import { Button } from "@/components/ui/button"
import { Field, Input } from "@/components/ui/fields"
import { Modal } from "@/components/ui/overlay"
import { ErrorNote } from "@/components/ui/panel"
import { Select } from "@/components/ui/select"
import { usePoll } from "@/lib/usePoll"

const OWN = "name:"

export function Client({ who, from, onNamed }: { who?: Who; from?: Origin | null; onNamed(): void }) {
  const [open, setOpen] = useState(false)
  if (!who) return null
  return (
    <span>
      {who.name}{who.version ? ` ${who.version}` : ""}{from ? `, from ${from.place}` : ""}
      {from ? <button type="button" onClick={() => setOpen(true)} className="ml-2 rounded-sm underline underline-offset-3 hover:text-fg">{who.how === "hand" ? "Change the name" : who.how ? "Not right?" : "Name this client"}</button> : null}
      {from && open ? <Naming who={who} from={from} onClose={() => setOpen(false)} onNamed={onNamed} /> : null}
    </span>
  )
}

function Naming({ who, from, onClose, onNamed }: { who: Who; from: Origin; onClose(): void; onNamed(): void }) {
  const known = usePoll("clients", () => api.clients(), { intervalMs: 3_600_000 }), by = who.how === "hand", own = by && who.id.startsWith(OWN)
  const [pick, setPick] = useState(own ? OWN : who.how ? who.id : ""), [name, setName] = useState(own ? who.name : ""), [busy, setBusy] = useState(false), [error, setError] = useState("")
  const client = pick === OWN ? (name.trim() ? OWN + name.trim() : "") : pick
  const say = async (to: string | null) => {
    setBusy(true); setError("")
    try { await api.control.nameClient(from.key, to); onNamed(); onClose() } catch (e) { setError(e instanceof Error ? e.message : String(e)); setBusy(false) }
  }
  return (
    <Modal open onOpenChange={(o) => { if (!o && !busy) onClose() }} title="Name this client" description={`Holds for every request from ${from.place} with the same library, earlier ones too.`}
      footer={<>{by ? <Button className="mr-auto" disabled={busy} onClick={() => void say(null)}>Take the name back</Button> : null}<Button disabled={busy} onClick={onClose}>Cancel</Button><Button variant="primary" disabled={busy || !client || (by && client === who.id)} onClick={() => void say(client)}>Save</Button></>}>
      <form className="grid gap-4" onSubmit={(e) => { e.preventDefault(); if (client && !busy) void say(client) }}>
        <Field label="Client">{(c) => <Select {...c} value={pick} onChange={setPick} placeholder="Choose a client" options={[{ value: OWN, title: "A name of your own" }, ...(known.data?.clients ?? []).map((w) => ({ value: w.id, title: w.name }))]} />}</Field>
        {pick === OWN ? <Field label="Name">{(c) => <Input {...c} autoFocus maxLength={40} value={name} onChange={(e) => setName(e.target.value)} />}</Field> : null}
        {error || known.error ? <ErrorNote>{error ? `The name was not saved: ${error}` : "The known clients did not load. A name of your own works."}</ErrorNote> : null}
      </form>
    </Modal>
  )
}
