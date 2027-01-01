// Choices that stand in more than one place: how pages and drawings are shown, an alias and its level of thinking; and the mark of each kind.
import { IconCode, IconDeviceDesktop, IconDeviceMobile, IconLetterCase, IconVector } from "@tabler/icons-react"
import { cn } from "cn"

import { Avatar } from "@/components/avatar"
import { Segmented } from "@/components/ui/segmented"
import type { Width } from "@/features/chat/live-page"
import { baseOf, effortsOf, modelLooks, type Model } from "@/features/chat/store"
import { lookOf } from "@/lib/avatar"
import { aliasName } from "@/lib/format"
import { levelName, type Kind } from "./domain"
import type { View } from "./Output"
import { useCompare } from "./store"

export const KIND_ICON: Record<Kind, typeof IconCode> = { text: IconLetterCase, html: IconCode, svg: IconVector }
export const ViewChoice = ({ kind, value, onChange }: { kind: Kind; value: View; onChange(v: View): void }) =>
  <Segmented<View> label="Show as" value={value} onChange={onChange} options={[{ value: "shown", label: kind === "svg" ? "Picture" : "Preview" }, { value: "code", label: "Code" }]} />
export const WidthChoice = ({ value, onChange }: { value: Width; onChange(v: Width): void }) =>
  <Segmented<Width> label="Width of the page" value={value} onChange={onChange} options={[{ value: "desktop", label: <><IconDeviceDesktop aria-hidden="true" className="size-4" /><span className="max-sm:sr-only">Desktop</span></> }, { value: "phone", label: <><IconDeviceMobile aria-hidden="true" className="size-4" /><span className="max-sm:sr-only">Phone</span></> }]} />

/** Every alias that is served, to choose one. `there`: those that are in it. */
export function AliasList({ there, onPick }: { there: readonly string[]; onPick(id: string): void }) {
  const models = useCompare((s) => s.models) ?? [], about = useCompare((s) => s.about), looks = modelLooks(models), base = baseOf(models)
  return models.map((m) => (
    <button key={m.id} type="button" onClick={() => onPick(m.id)} className="flex w-full items-start gap-2.5 rounded-md px-2 py-1.5 text-left hover:bg-raised">
      <Avatar look={lookOf(looks, m.id)} size={28} className="mt-0.5" />
      <span className="min-w-0 flex-1"><span className="block font-medium [overflow-wrap:anywhere]">{aliasName(m.id, base)}{there.includes(m.id) ? <span className="font-normal text-fg-3">, once more</span> : null}</span>
        {about[m.id] ? <span className="line-clamp-2 text-sm text-pretty text-fg-3">{about[m.id]}</span> : null}</span>
    </button>
  ))
}

/** The levels of thinking of an alias, one of them chosen; "": its own. */
export function Levels({ model, value, name, onChange }: { model: Model | undefined; value: string; name: string; onChange(v: string): void }) {
  const choices = [{ value: "", title: "As the alias has it", about: model?.usual ? levelName(model.usual) : "" }, ...effortsOf(model, value).map((v) => ({ value: v, title: levelName(v), about: "" }))]
  return (
    <>
      <p className="px-2.5 pt-1.5 pb-1 text-sm text-fg-3">Thinking</p>
      <div role="radiogroup" aria-label={`Thinking of ${name}`}>
        {choices.map((c) => (
          <button key={c.value} type="button" role="radio" aria-checked={c.value === value} onClick={() => onChange(c.value)} className={cn("flex min-h-8 w-full items-center gap-2 rounded-md px-2.5 text-left hover:bg-hover", c.value === value && "bg-raised font-medium")}>
            <span className="flex-1">{c.title}</span>{c.about ? <span className="text-sm font-normal text-fg-3">{c.about}</span> : null}
          </button>
        ))}
      </div>
    </>
  )
}
