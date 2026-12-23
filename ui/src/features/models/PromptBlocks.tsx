/** What a new chat of an alias reads before the user's first message: the server's own answer, from the code that builds the prompt. */
import { useEffect, useState } from "react"
import { IconChevronRight } from "@tabler/icons-react"

import { api } from "@/api/client"
import { ErrorNote, Panel, Skeleton } from "@/components/ui/panel"
import { int } from "@/lib/format"
import { errorText, type Skill } from "./domain"

interface Block { name: string; text: string; tokens: number }
const NAMES: Record<string, string> = {
  rules: "The server's rules for its own tools", alias: "This alias's instructions", skills: "Skills it may load", preferences: "Your preferences, to follow",
  tool: "The server's own tools", notes: "Saved notes, as data", format: "The model's format",
}

/** `stamp` changes when the saved alias does. */
export function PromptBlocks({ name, stamp, skills }: { name: string; stamp: string; skills?: Skill[] }) {
  const [got, setGot] = useState<{ blocks?: Block[]; error?: string }>({})
  useEffect(() => {
    let gone = false
    api.lora.prompt(name).then((r) => { if (!gone) setGot({ blocks: r.blocks }) }, (e: unknown) => { if (!gone) setGot({ error: errorText(e) }) })
    return () => { gone = true }
  }, [name, stamp])
  const title = (b: Block) => {
    const id = b.name.startsWith("skill:") ? b.name.slice(6) : ""
    return id ? `Skill ${skills?.find((s) => s.id === id)?.name ?? id}, always in the prompt` : NAMES[b.name] ?? b.name
  }
  const total = got.blocks?.reduce((n, b) => n + b.tokens, 0)
  return (
    <Panel title="What the model reads before your message" note={total ? `${int(total)} tokens` : undefined}>
      {got.error ? <ErrorNote>This could not be read: {got.error}</ErrorNote> : !got.blocks ? <Skeleton className="h-24" /> : (
        <ul className="divide-y divide-line">
          {got.blocks.map((b, i) => (
            <li key={i}>
              <details className="group">
                <summary className="flex min-h-9 list-none items-center gap-1.5 rounded-sm py-1.5 [&::-webkit-details-marker]:hidden">
                  <IconChevronRight aria-hidden="true" className="size-4 shrink-0 text-fg-3 transition-transform group-open:rotate-90" />
                  <span className="min-w-0 flex-1 [overflow-wrap:anywhere]">{title(b)}</span><span className="num text-sm text-fg-3">{int(b.tokens)}</span>
                </summary>
                <pre className="mb-3 max-h-96 overflow-y-auto font-mono text-sm leading-6 break-words whitespace-pre-wrap text-fg-2">{b.text}</pre>
              </details>
            </li>
          ))}
        </ul>
      )}
      <p className="mt-3 text-sm text-fg-3">As the engine has it for a new chat that thinks. An application's own tools and instructions come before the saved notes.</p>
    </Panel>
  )
}
