import { Link } from "react-router"

import { Field } from "@/components/ui/fields"
import { Select } from "@/components/ui/select"
import { link, whyNot } from "@/features/templates/domain"
import { useTemplates } from "@/features/templates/feed"
import { Explained, TemplateArt } from "./Art"

/** Which text makes the prompt of an alias out of a conversation: the model's own or one of the Template studio. Nothing on a server without it. */
export function ChatTemplate({ value, problem, onChange }: { value: string | undefined; /** Why the server uses the original instead. */ problem?: string | null; onChange(id: string | undefined): void }) {
  const { data } = useTemplates()
  if (!data || data.supported === false) return null
  const now = data.templates.find((t) => t.id === value), gone = !!value && !now
  return (
    <div className="grid gap-3">
      <Explained art={<TemplateArt own={!!value} />}>{now ? now.about || "Turns, tools and thinking are written into the prompt as this template says." : "Turns, tools and thinking are written into the prompt as the model learned it."}</Explained>
      <Field label="Chat template" error={gone ? `“${value}” is not there any more, so the original is used. Choose another one.` : problem && value ? `The original is used now: ${problem}` : undefined}
        hint={<>For requests that name none. <Link to={now ? link(now.id) : "/templates"} className="rounded-sm underline underline-offset-3 hover:text-fg">{now ? "Look at it in the Template studio" : "Make one in the Template studio"}</Link></>}>
        {(c) => <Select {...c} className="w-full" value={value ?? ""} onChange={(id) => onChange(id || undefined)} options={[
          { value: "", title: "The original", about: "Comes with the model." },
          ...data.templates.map((t) => { const why = whyNot(t); return { value: t.id, title: t.name, about: why || t.about, disabled: !!why && t.id !== value } }),
          ...(gone ? [{ value: value!, title: value!, about: "Not there any more." }] : []),
        ]} />}
      </Field>
    </div>
  )
}
