import { Link } from "react-router"

import { Field } from "@/components/ui/fields"
import { Select } from "@/components/ui/select"
import { useTemplates } from "@/features/thinking/feed"
import { int } from "@/lib/format"
import { Explained, ThinkingArt } from "./Art"

/** Which template leads the thinking of an alias; "" is none. Nothing on a server without templates. */
export function ThinkingTemplate({ value, onChange }: { value: string; onChange(name: string): void }) {
  const { data } = useTemplates(), now = data?.templates.find((t) => t.name === value)
  if (!data) return null
  return (
    <div className="grid gap-3">
      <Explained art={<ThinkingArt shares={now?.phases.map((p) => p.share) ?? []} />}>
        {now ? `The thinking goes through ${now.phases.length === 1 ? "one heading" : `${now.phases.length} headings`} and aims for about ${int(now.target_tokens)} tokens. The model may take longer.` : "The model thinks as it likes, for as long as it likes."}
      </Explained>
      <Field label="Thinking template" hint={<>For requests that name none. <Link to={now ? `/thinking/${encodeURIComponent(now.name)}` : "/thinking"} className="rounded-sm underline underline-offset-3 hover:text-fg">{now ? "Look at it in the Thinking studio" : "Make and try them in the Thinking studio"}</Link></>}
        error={value && !now ? `The template “${value}” is not there any more. Choose another one, or None.` : undefined}>
        {(c) => <Select {...c} className="w-full" value={value} placeholder={value || "None"} onChange={onChange} options={[
          { value: "", title: "None", about: "The model thinks in its own way." },
          ...data.templates.map((t) => ({ value: t.name, title: t.title || t.name, about: t.about || t.phases.map((p) => p.text).join(" ") })),
        ]} />}
      </Field>
    </div>
  )
}
