// Two rows of the chat's settings (composer.tsx): how many tool calls a reply may make, and whether it goes on by itself with open steps.
import { useState } from "react"

import { Field, Input, Switch } from "@/components/ui/fields"
import { Select } from "@/components/ui/select"
import { int } from "@/lib/format"
import { chat, useChat } from "./threads"
import { GO_ON } from "./unfinished"

const CALLS = [16, 50, 100], OWN = "own", ALIAS = ""

export function Limits() {
  const calls = useChat((s) => s.calls), alias = useChat((s) => s.models.find((m) => m.id === s.model)?.calls), goOn = useChat((s) => s.goOn) ?? GO_ON
  const [own, setOwn] = useState(calls !== undefined && calls > 0 && !CALLS.includes(calls)), none = alias ? "0" : ALIAS
  const choose = (v: string) => { setOwn(v === OWN); if (v !== OWN) chat().setCalls(v === ALIAS ? undefined : Number(v)) }
  const commit = (v: string) => { const n = Math.round(Number(v)); if (n >= 1) chat().setCalls(n) }
  return (
    <>
      <Field label="Tool calls" hint={calls === undefined && alias ? `${int(alias)} in one reply, as the alias is set.` : "The most in one reply. Your next message starts the count anew."}>
        {(control) => (
          <div className="flex items-center gap-3">
            <Select {...control} className="min-w-0 flex-1" value={own ? OWN : calls === undefined ? ALIAS : calls === 0 ? none : String(calls)} onChange={choose}
              options={[...(alias ? [{ value: ALIAS, title: `${int(alias)}, from the alias` }] : []), { value: none, title: "No limit" }, ...CALLS.map((n) => ({ value: String(n), title: int(n) })), { value: OWN, title: "Own number" }]} />
            {own ? <Input key={calls} type="number" min={1} step={1} defaultValue={calls || ""} aria-label="Most tool calls" className="num w-22" onBlur={(e) => commit(e.target.value)} onKeyDown={(e) => { if (e.key === "Enter") commit(e.currentTarget.value) }} /> : null}
          </div>
        )}
      </Field>
      <div className="flex items-center gap-3">
        <p className="min-w-0 flex-1"><span className="block text-sm font-medium text-fg-2">Go on with open steps</span><span className="block text-sm text-pretty text-fg-3">When a reply ends before its to-do list does, and does not wait for you.</span></p>
        <Switch label="Go on with open steps" checked={goOn} onCheckedChange={chat().setGoOn} />
      </div>
    </>
  )
}
