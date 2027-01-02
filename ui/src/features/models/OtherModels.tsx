/** What the page shows of an alias that belongs to another model than the one in use, or to several. */
import type { ReactNode } from "react"
import { IconLock } from "@tabler/icons-react"

import { api } from "@/api/client"
import { Button } from "@/components/ui/button"
import { Panel } from "@/components/ui/panel"
import { toast } from "@/components/ui/toast"
import { errorText, inWords, modelTitle, type AliasesData, type AliasRow, type Setting } from "./domain"

/** Serve an alias of model `home` under the model in use too, or no longer. At once, with Undo. */
async function setActive(name: string, home: string, data: AliasesData, on: boolean, onChange: () => void): Promise<void> {
  const put = async (to: boolean) => {
    try { await api.lora.setActive(name, home, to) } finally { onChange() }
  }
  try {
    await put(on)
    toast(on ? `${name} is active for ${data.model?.title} too` : `${name} is off for ${data.model?.title}. ${modelTitle(data, home)} keeps it`,
      { action: { label: "Undo", run: () => void put(!on).catch((e) => toast(`Undo failed: ${errorText(e)}`, { tone: "err" })) } })
  } catch (e) {
    toast(`Could not ${on ? "activate" : "deactivate"} ${name}: ${errorText(e)}`, { tone: "err" })
  }
}

/** Why the model in use cannot have an alias of another one, or "". */
const cannotActivate = (a: AliasRow, data: AliasesData): string =>
  a.protected ? "Built in: it stays with its model." : data.aliases.some((o) => o.name === a.name) ? `${data.model?.title} has an alias of this name.` : a.status !== "live" && a.status !== "testing" ? "Only a live or testing alias can be activated." : ""

/** Switches an alias of model `home` on for the one in use, or says why not. */
export function Activate({ a, home, data, onChange }: { a: AliasRow; home: string; data: AliasesData; onChange(): void }) {
  const why = cannotActivate(a, data)
  return why ? <span className="text-sm text-fg-3">{why}</span> : <Button size="sm" onClick={() => void setActive(a.name, home, data, true, onChange)}>Activate for this model</Button>
}

/** Over the form: which models the alias is of, and the switch for the one in use. Nothing for an alias of one model that is in use. */
export function WhichModels({ row, home, away, data, onChange }: { row: AliasRow; home: string | undefined; away: boolean; data: AliasesData; onChange(): void }) {
  const here = data.model?.title, rest = (row.models ?? []).filter((m) => m !== data.model?.id).map((m) => modelTitle(data, m))
  if (!home || !here || (!away && !rest.length)) return null
  const owner = modelTitle(data, home), also = rest.filter((t) => t !== owner)
  return away ? (
    <Panel title={`Needs ${owner}`} actions={<Activate a={row} home={home} data={data} onChange={onChange} />}>
      <p className="text-pretty text-fg-2">{here} is in use now. {row.protected ? "" : `You can change this alias here, and the changes count as soon as ${owner} runs${also.length ? `. It is also active for ${inWords(also)}` : ""}.`}</p>
    </Panel>
  ) : (
    <Panel title={`Shared with ${inWords(rest)}`} actions={home !== data.model?.id ? <Button size="sm" onClick={() => void setActive(row.name, home, data, false, onChange)}>Deactivate for this model</Button> : undefined}>
      <p className="text-pretty text-fg-2">{home !== data.model?.id ? `This alias was made for ${owner}. ` : ""}It is one alias: what you change here changes there too.{row.lacks?.length || row.kept?.adapters.length || row.kept?.packs?.length ? ` What ${here} does not have stays in it, unused.` : ""}</p>
    </Panel>
  )
}

/** Settings that are in the alias and cannot be changed here, with one line that says why. */
export function Shut({ why, rows }: { why: ReactNode; rows: Setting[] }) {
  return (
    <div className="grid gap-2">
      <p className="flex items-start gap-2 text-sm text-pretty text-fg-3"><IconLock aria-hidden="true" className="mt-0.5 size-4 shrink-0" /><span>{why}</span></p>
      {rows.length ? (
        <dl className="divide-y divide-line border-t border-line text-fg-3">
          {rows.map((r) => <div key={r.label} className="flex flex-wrap justify-between gap-x-4 py-2"><dt>{r.label}</dt><dd className="num">{r.value}</dd></div>)}
        </dl>
      ) : null}
    </div>
  )
}
