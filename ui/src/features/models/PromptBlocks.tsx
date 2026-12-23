/** What a new chat of an alias reads before the user's first message: the server's own answer, from the code that builds the prompt. */
import { useEffect, useState } from "react"
import { IconChevronRight } from "@tabler/icons-react"
import { cn } from "cn"

import { api } from "@/api/client"
import { Rows } from "@/components/motion"
import { Legend, Meter } from "@/components/ui/meter"
import { ErrorNote, Panel, Skeleton } from "@/components/ui/panel"
import { int } from "@/lib/format"
import { errorText, type Skill } from "./domain"

interface Block { name: string; text: string; tokens: number }
const NAMES: Record<string, string> = {
  rules: "The server's rules for its own tools", alias: "This alias's instructions", skills: "Skills it may load", preferences: "Your preferences, to follow",
  tool: "The server's own tools", notes: "Saved notes, as data", format: "The model's format",
}

/** What the owner can change; the rest belongs to the server and the model. */
const yours = (b: Block) => /^(alias|skills?|preferences|notes)\b/.test(b.name)

/** `stamp` changes when the saved alias does. */
export function PromptBlocks({ name, stamp, skills }: { name: string; stamp: string; skills?: Skill[] }) {
  const [got, setGot] = useState<{ blocks?: Block[]; error?: string }>({})
  useEffect(() => {
    let gone = false
    api.lora.prompt(name).then((r) => { if (!gone) setGot({ blocks: r.blocks }) }, (e: unknown) => { if (!gone) setGot({ error: errorText(e) }) })
    return () => { gone = true }
  }, [name, stamp])
  const [at, setAt] = useState<number | null>(null)
  // "format" stands between the others several times: a block is known by its name and how many of that name came before
  const keyOf = (b: Block, i: number) => `${b.name} ${got.blocks!.slice(0, i).filter((o) => o.name === b.name).length}`
  const title = (b: Block) => {
    const id = b.name.startsWith("skill:") ? b.name.slice(6) : ""
    return id ? `Skill ${skills?.find((s) => s.id === id)?.name ?? id}, always in the prompt` : NAMES[b.name] ?? b.name
  }
  const total = got.blocks?.reduce((n, b) => n + b.tokens, 0)
  return (
    <Panel title="What the model reads before your message" note={total ? `${int(total)} tokens` : undefined} signal={total} light="var(--read)" className="lg:min-h-0 lg:shrink" bodyClassName="lg:min-h-0 lg:overflow-y-auto">
      {got.error ? <ErrorNote>This could not be read: {got.error}</ErrorNote> : !got.blocks ? <Skeleton className="h-24" /> : (
        <>
        <Meter className="h-3" total={total ?? 0} label={`${int(total)} tokens, in the order they are read`}
          parts={got.blocks.map((b, i) => ({ label: title(b), value: b.tokens, className: cn(yours(b) ? "bg-read" : "bg-fg-3", "transition-[width,opacity] duration-300", at !== null && at !== i && "opacity-30") }))} />
        <div className="mt-2 mb-2"><Legend items={[{ label: "Yours", className: "bg-read" }, { label: "The server's", className: "bg-fg-3" }]} /></div>
        <Rows className="divide-y divide-line">
          {got.blocks.map((b, i) => (
            <li key={keyOf(b, i)} onPointerEnter={() => setAt(i)} onPointerLeave={() => setAt(null)} onFocus={() => setAt(i)} onBlur={() => setAt(null)}>
              <details className="group">
                <summary className="flex min-h-9 list-none items-center gap-1.5 rounded-sm py-1.5 [&::-webkit-details-marker]:hidden">
                  <IconChevronRight aria-hidden="true" className="size-4 shrink-0 text-fg-3 transition-transform group-open:rotate-90" />
                  <span className="min-w-0 flex-1 [overflow-wrap:anywhere]">{title(b)}</span><span className="num text-sm text-fg-3">{int(b.tokens)}</span>
                </summary>
                <div className="group-open:unfold"><pre className="mb-3 max-h-96 overflow-y-auto font-mono text-sm leading-6 break-words whitespace-pre-wrap text-fg-2">{b.text}</pre></div>
              </details>
            </li>
          ))}
        </Rows>
        </>
      )}
      <p className="mt-3 text-sm text-fg-3">As the engine has it for a new chat that thinks. An application's own tools and instructions come before the saved notes.</p>
    </Panel>
  )
}
