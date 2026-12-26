import { Link } from "react-router"

import { Field } from "@/components/ui/fields"
import { SelectMany } from "@/components/ui/select"
import { AMONG } from "@/features/thinking/domain"
import { useTemplates } from "@/features/thinking/feed"
import { int } from "@/lib/format"
import { Explained, PickArt, ThinkingArt } from "./Art"

/** Which template leads the thinking of an alias: none, one, or several of which the engine picks one for each message. Nothing on a server without templates. */
export function ThinkingTemplate({ value, onChange }: { value: string[]; onChange(names: string[]): void }) {
  const { data } = useTemplates()
  if (!data) return null
  const known = value.flatMap((n) => data.templates.find((t) => t.name === n) ?? []), gone = value.filter((n) => !known.some((t) => t.name === n)), now = value.length === 1 ? known[0] : undefined
  return (
    <div className="grid gap-3">
      <Explained art={value.length > 1 ? <PickArt among={known.map((t) => t.phases.map((p) => p.share))} /> : <ThinkingArt shares={now?.phases.map((p) => p.share) ?? []} />}>
        {value.length > 1 ? "The engine picks one for each message, or none. It goes by the message, by what was said before, and by when each template says it should be used. The reply does not wait for the choice."
          : now ? `The thinking goes through ${now.phases.length === 1 ? "one heading" : `${now.phases.length} headings`} and aims for about ${int(now.target_tokens)} tokens. The model may take longer.` : "The model thinks as it likes, for as long as it likes."}
      </Explained>
      <Field label="Thinking template" hint={<>None, one, or up to {AMONG}. For requests that name none. <Link to={now ? `/thinking/${encodeURIComponent(now.name)}` : "/thinking"} className="rounded-sm underline underline-offset-3 hover:text-fg">{now ? "Look at it in the Thinking studio" : value.length ? "See which one would be picked in the Thinking studio" : "Make and try them in the Thinking studio"}</Link></>}
        error={gone.length ? `${gone.map((n) => `“${n}”`).join(", ")} ${gone.length === 1 ? "is" : "are"} not there any more. Take ${gone.length === 1 ? "it" : "them"} out of the choice.` : undefined}>
        {(c) => <SelectMany {...c} className="w-full" most={AMONG} value={value} onChange={onChange} options={[
          { value: "", title: "None", about: "The model thinks in its own way." },
          ...data.templates.map((t) => ({ value: t.name, title: t.title || t.name, about: t.about || t.phases.map((p) => p.text).join(" ") })),
          ...gone.map((n) => ({ value: n, title: n, about: "Not there any more." })),
        ]} />}
      </Field>
    </div>
  )
}
