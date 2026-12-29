/** The text of a block, and what the assistant changed in a flow. */
import { useLayoutEffect, useRef } from "react"
import { cn } from "cn"

import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Textarea } from "@/components/ui/fields"
import { diffBlocks, type Block, type BlockChange, type Line } from "./domain"

export const BLOCK_CHANGE: Record<BlockChange["what"], string> = { new: "New", gone: "Taken away", changed: "Changed", moved: "Another place", off: "Switched off", on: "Switched on", settings: "Name or limits" }

/** A text with the lines that went and those that came. */
export function Lines({ label, lines }: { label: string; lines: Line[] }) {
  return (
    <pre tabIndex={0} aria-label={label} className="m-0 max-h-80 overflow-auto rounded-md border border-line-strong bg-bg py-2 font-mono text-sm leading-6">
      {lines.map((l, n) => <span key={n} className={cn("block px-3", l.mark === "+" ? "bg-raised text-ok" : l.mark === "-" ? "text-err line-through" : "text-fg-2")}>{`${l.mark} ${l.text}`}</span>)}
    </pre>
  )
}

/** What the assistant changed, block by block and line by line, until it is taken or undone. */
export function Change({ before, now, busy, accept, undo }: { before: Block[]; now: Block[]; busy: boolean; accept(): void; undo(): void }) {
  const changes = diffBlocks(before, now)
  return (
    <section aria-label="Change by the assistant" className="flex flex-col gap-3">
      <div className="flex flex-wrap items-center gap-2 text-sm">
        <p role="status" className="min-w-0 flex-1">The assistant changed the blocks. Read it before you take it.</p>
        <Button size="sm" variant="primary" disabled={busy} onClick={accept}>Accept</Button>
        <Button size="sm" disabled={busy} onClick={undo}>Undo</Button>
      </div>
      {changes.map((c, i) => (
        <div key={i} className="flex flex-col gap-1.5">
          <p className="flex items-center gap-2 text-sm font-medium">{c.name}<Badge tone={c.what === "new" || c.what === "on" ? "ok" : c.what === "gone" ? "err" : "neutral"}>{BLOCK_CHANGE[c.what]}</Badge></p>
          {c.lines.length ? (
            <Lines label={`The changed lines of ${c.name}`} lines={c.lines} />
          ) : null}
        </div>
      ))}
      {changes.length ? null : <p className="text-sm text-fg-3">Nothing is different.</p>}
    </section>
  )
}

/** `follow`: the text is being written, and its end stays in sight. `fill`: as high as what holds it, which has the frame. */
export function Editor({ text, setText, follow = false, label = "Code", fill = false }: { text: string; setText(v: string): void; follow?: boolean; label?: string; fill?: boolean }) {
  const lines = text.split("\n").length, numbers = useRef<HTMLPreElement>(null), box = useRef<HTMLTextAreaElement>(null)
  useLayoutEffect(() => { if (follow) box.current!.scrollTop = box.current!.scrollHeight }, [follow, text])
  return (
    <div style={{ height: fill ? "100%" : `${Math.min(Math.max(lines, 6), 15) * 1.5 + 1.25}rem` }} className={cn("flex font-mono text-sm leading-6", !fill && "rounded-md border border-line-strong bg-bg focus-within:outline-2 focus-within:outline-offset-2 focus-within:outline-ember")}>
      <pre ref={numbers} aria-hidden="true" className="num m-0 shrink-0 overflow-hidden border-r border-line px-2 py-2 text-right leading-6 text-fg-3 select-none">{Array.from({ length: lines }, (_, i) => i + 1).join("\n")}</pre>
      <Textarea ref={box} aria-label={label} spellCheck={false} autoCapitalize="off" autoComplete="off" wrap="off" value={text}
        className="h-full min-w-0 flex-1 resize-none rounded-none border-0 bg-transparent px-3 py-2 font-mono text-sm leading-6 whitespace-pre focus-visible:outline-0"
        onScroll={(e) => { if (numbers.current) numbers.current.scrollTop = e.currentTarget.scrollTop }} onChange={(e) => setText(e.target.value)} />
    </div>
  )
}
