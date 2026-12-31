/** Which of several templates the engine would pick for a message, asked without a reply. */
import { useEffect, useRef, useState } from "react"

import { api } from "@/api/client"
import { Button } from "@/components/ui/button"
import { Field, Textarea } from "@/components/ui/fields"
import { ErrorNote, Panel } from "@/components/ui/panel"
import { Select, SelectMany } from "@/components/ui/select"
import { errorText } from "@/features/models/domain"
import { useAliases } from "@/features/tools/feed"
import { AMONG, namesOf, whyNone, type Picked, type Row } from "./domain"
import { Odds } from "./Odds"

export function WhichOne({ rows }: { rows: Row[] }) {
  const aliases = (useAliases().data?.aliases ?? []).filter((a) => namesOf(a.defaults?.thinking_template).length > 1)
  const [message, setMessage] = useState(""), [alias, setAlias] = useState(""), [own, setOwn] = useState<string[] | null>(null), [asking, setAsking] = useState(false), [got, setGot] = useState<{ of: string; picked: Picked } | null>(null), [error, setError] = useState("")
  const stop = useRef<AbortController>(null)
  useEffect(() => () => stop.current?.abort(), [])
  const from = aliases.find((a) => a.name === alias), chosen = (own ?? rows.slice(0, AMONG).map((t) => t.name)).filter((n) => rows.some((t) => t.name === n)), names = from ? namesOf(from.defaults?.thinking_template) : chosen
  const of = JSON.stringify([message.trim(), from?.name, names]), title = (name: string) => rows.find((t) => t.name === name)?.title || name
  const ask = async () => {
    const c = (stop.current = new AbortController())
    setAsking(true); setError("")
    try { setGot({ of, picked: (await api.thinking.pick({ message: message.trim(), ...(from ? { alias: from.name } : { templates: names }) }, c.signal)) as Picked }) } catch (e) { if (!c.signal.aborted) setError(errorText(e)) } finally { if (!c.signal.aborted) setAsking(false) }
  }
  const picked = got?.of === of ? got.picked : null
  return (
    <Panel title="Which one would be picked?" note="Asks the engine, without a reply" className="mt-4">
      <div className="grid items-start gap-x-8 gap-y-4 lg:grid-cols-2">
        <form className="grid gap-3" onSubmit={(e) => { e.preventDefault(); void ask() }}>
          <Field label="A message">{(c) => <Textarea {...c} rows={3} className="field-sizing-content max-h-60 min-h-20 resize-none py-1.5" placeholder="As a user would write it" value={message} onChange={(e) => setMessage(e.target.value)} />}</Field>
          {aliases.length ? <Field label="Pick from">{(c) => <Select {...c} className="w-full" value={from?.name ?? ""} onChange={setAlias} options={[{ value: "", title: "Templates I choose" }, ...aliases.map((a) => ({ value: a.name, title: a.name, about: namesOf(a.defaults?.thinking_template).map(title).join(", "), group: "What an alias has" }))]} />}</Field> : null}
          {from ? null : <Field label="Templates" error={chosen.length < 2 ? "Choose at least two: with only one there is nothing to pick." : undefined}>{(c) => <SelectMany {...c} className="w-full" most={AMONG} value={chosen} onChange={setOwn} placeholder="Choose two or more" options={rows.map((t) => ({ value: t.name, title: t.title || t.name, about: t.about }))} />}</Field>}
          <Button type="submit" className="justify-self-start" disabled={asking || !message.trim() || names.length < 2}>{asking ? "Asking…" : "Ask"}</Button>
        </form>
        <div aria-live="polite" className="min-w-0">
          {error ? <ErrorNote>No answer: {error}</ErrorNote> : picked ? <>
            <p className="mb-3 text-pretty">{picked.name ? <><span className="font-medium">{title(picked.name)}</span> would lead the thinking.</> : <><span className="font-medium">No template</span>: {whyNone(picked)}.</>}</p>
            <Odds picked={picked} title={title} />
          </> : <p className="text-sm text-pretty text-fg-3">The engine reads the message and the line “When should it be used?” of each template. When none fits, or it is not sure, the model thinks without a template. In a conversation it also reads what was said before.</p>}
        </div>
      </div>
    </Panel>
  )
}
