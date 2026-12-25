/** What the model fills in, a row each, and where that differs from what the code takes. */
import { useState } from "react"
import { IconPlus, IconX } from "@tabler/icons-react"

import { Rows } from "@/components/motion"
import { Button, IconButton } from "@/components/ui/button"
import { Input, Switch } from "@/components/ui/fields"
import { Select } from "@/components/ui/select"
import { Panel } from "@/components/ui/panel"
import { paramDraft, PARAMS_MAX, type ParamDraft, type ParamType, type Place } from "./domain"
import { driftOf, fromCode, intoCode, missingIn, signatureOf } from "./signature"

const TYPES: Record<ParamType, [string, string]> = {
  string: ["Text", "Any words, a name, a link."], integer: ["Whole number", "Such as 30, without a fraction."], number: ["Number", "Also with a fraction, such as 0.5."], boolean: ["Yes or no", "A switch."],
}

export function Params({ list, set, code, setCode, said }: { list: ParamDraft[]; set(next: ParamDraft[]): void; code: string; setCode(code: string): void; said(at: Place): string | undefined }) {
  const [few, setFew] = useState<number[]>([])          // the rows whose field for the choices was asked for
  const edit = (id: number, to: Partial<ParamDraft>) => set(list.map((p) => (p.id === id ? { ...p, ...to } : p)))
  const sig = signatureOf(code), drift = driftOf(sig, list), missing = sig ? missingIn(sig, list) : []
  return (
    <Panel title="What the model fills in">
      {list.length ? (
        <Rows className="divide-y divide-line border-b border-line">
          {list.map((p, i) => {
            const at = p.name || `parameter ${i + 1}`, why = said(`param ${p.id}`), choices = p.type !== "boolean" && (!!p.choices || few.includes(p.id))
            return (
              <li key={p.id} className="grid grid-cols-[minmax(0,1fr)_auto] gap-x-3 gap-y-2 py-3 first:pt-0 sm:grid-cols-[minmax(0,1fr)_9rem_auto_auto]">
                <Input aria-label={`Name of parameter ${i + 1}`} aria-invalid={why ? true : undefined} placeholder="name" autoComplete="off" autoCapitalize="off" spellCheck={false} className="font-mono" value={p.name} onChange={(e) => edit(p.id, { name: e.target.value })} />
                <Select aria-label={`Type of ${at}`} className="max-sm:order-1" value={p.type} onChange={(type) => edit(p.id, { type: type as ParamType })} options={Object.entries(TYPES).map(([value, [title, about]]) => ({ value, title, about }))} />
                <label className="flex items-center gap-2 text-sm max-sm:order-1"><Switch label={`${at} is required`} checked={p.required} onCheckedChange={(required) => edit(p.id, { required })} />Required</label>
                <IconButton label={`Remove ${at}`} onClick={() => set(list.filter((x) => x.id !== p.id))}><IconX /></IconButton>
                <div className="col-span-full flex flex-wrap items-center gap-2 max-sm:order-2">
                  <Input aria-label={`What ${at} is`} placeholder="What it is, in a few words" className="min-w-0 flex-1 basis-52" value={p.about} onChange={(e) => edit(p.id, { about: e.target.value })} />
                  {choices ? <Input aria-label={`Choices of ${at}`} autoFocus={!p.choices} placeholder="Only these, with commas" className="min-w-0 flex-1 basis-52" value={p.choices} onChange={(e) => { if (!few.includes(p.id)) setFew([...few, p.id]); edit(p.id, { choices: e.target.value }) }} />
                    : p.type === "boolean" ? null : <Button size="sm" variant="ghost" aria-label={`Only certain values for ${at}`} onClick={() => setFew([...few, p.id])}>Only certain values</Button>}
                </div>
                {why ? <p role="alert" className="col-span-full text-sm text-err max-sm:order-3">{why}</p> : null}
              </li>
            )
          })}
        </Rows>
      ) : drift.length ? null : <p className="text-sm text-fg-3">Nothing: the model just calls it.</p>}
      {drift.length ? (
        <div role="status" className="mt-3 flex flex-wrap items-center gap-x-3 gap-y-2 text-sm">
          <ul className="min-w-0 flex-1 basis-60">{drift.map((d) => <li key={d.text} className={d.wrong ? "text-warn" : "text-fg-3"}>{d.text}</li>)}</ul>
          <span className="flex flex-wrap gap-2">
            <Button size="sm" onClick={() => set(fromCode(sig!, list))}>Take them from the code</Button>
            {missing.length ? <Button size="sm" onClick={() => setCode(intoCode(code, sig!, list))}>Add {missing.map((p) => p.name.trim()).join(", ")} to the code</Button> : null}
          </span>
        </div>
      ) : null}
      <Button size="sm" className="mt-3" disabled={list.length >= PARAMS_MAX} title={list.length >= PARAMS_MAX ? `At most ${PARAMS_MAX}` : undefined} onClick={() => set([...list, paramDraft()])}><IconPlus />Add parameter</Button>
    </Panel>
  )
}
