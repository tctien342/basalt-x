/** The thinking of a reply as this template will lead it, before anything was asked: which words the server puts in, and where. The first phase only has a name. */
import type { CSSProperties } from "react"
import { IconCornerDownRight } from "@tabler/icons-react"

import { Panel } from "@/components/ui/panel"
import { int } from "@/lib/format"
import { budget, phaseColor, type Draft } from "./domain"

/** Lines of text that nobody wrote yet: the same widths every time. */
const WIDTHS = [92, 100, 84, 96, 71, 98, 88, 62]

export function Preview({ draft }: { draft: Draft }) {
  const most = Math.max(...draft.phases.map((p) => p.share))
  return (
    <Panel title="How it will be led">
      <ol className="flex flex-col">
        {draft.phases.map((p, i) => {
          const lines = Math.max(1, Math.round((p.share / most) * 6)), last = i === draft.phases.length - 1
          return (
            <li key={p.id} style={{ "--c": phaseColor(i) } as CSSProperties} className="border-l-2 border-(--c) pb-3 pl-3 last:pb-0">
              {i ? <Inserted text={p.text.trim() || "No heading yet"} /> : <OwnWords name={p.text.trim() || "No name yet"} />}
              <div aria-hidden="true" className="my-2 flex flex-col gap-1.5">{Array.from({ length: lines }, (_, n) => <i key={n} className="h-1.5 rounded-full bg-[color-mix(in_oklab,var(--c)_30%,var(--raised))]" style={{ width: `${n === lines - 1 ? 46 : WIDTHS[(n + i * 3) % WIDTHS.length]}%` }} />)}</div>
              <p className="num text-sm text-pretty text-fg-3">{last ? `About ${int(budget(draft.target, p.share))} tokens. The model ends its thinking when it is done.` : `After about ${int(budget(draft.target, p.share))} tokens, at the end of a paragraph:`}</p>
            </li>
          )
        })}
      </ol>
    </Panel>
  )
}

/** The first phase: the server puts nothing in, the model begins as it does without a template. */
export const OwnWords = ({ name }: { name: string }) => <p className="text-sm text-pretty text-fg-3"><span className="font-medium text-fg [overflow-wrap:anywhere]">{name}</span> Only a name: the model begins in its own words.</p>

/** Words that the template put in, clearly not the model's. */
export function Inserted({ text, note = "put in" }: { text: string; note?: string }) {
  return (
    <p className="flex w-fit max-w-full items-start gap-1.5 rounded-sm border border-(--c) bg-[color-mix(in_oklab,var(--c)_16%,var(--surface))] px-2 py-1 text-sm">
      <IconCornerDownRight aria-hidden="true" className="mt-0.5 size-4 shrink-0" /><span className="min-w-0 font-medium [overflow-wrap:anywhere]">{text}</span><span className="shrink-0 text-fg-3">{note}</span>
    </p>
  )
}
