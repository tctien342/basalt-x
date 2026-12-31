import type { ReactNode } from "react"
import { cn } from "cn"

/** `index`: search vectors are made. It has no hue of its own: paper, the colour of the text. */
export type Tone = "neutral" | "ember" | "read" | "index" | "ok" | "warn" | "err"

const TONES: Record<Tone, string> = {
  neutral: "bg-raised text-fg-2",
  ember: "bg-ember/15 text-ember",
  read: "bg-read/15 text-read",
  index: "bg-raised text-fg",
  ok: "bg-ok/15 text-ok",
  warn: "bg-warn/15 text-warn",
  err: "bg-err/15 text-err",
}
export const DOTS: Record<Tone, string> = { neutral: "bg-fg-3", ember: "bg-ember", read: "bg-read", index: "bg-fg", ok: "bg-ok", warn: "bg-warn", err: "bg-err" }

/** A small label for a kind, tag or state. A state always says its word; the tone only supports it. */
export function Badge({ tone = "neutral", className, children, title }: { tone?: Tone; className?: string; children: ReactNode; title?: string }) {
  return <span title={title} className={cn("inline-flex h-5 max-w-full shrink-0 items-center gap-1 truncate rounded-sm px-1.5 text-xs font-medium transition-colors", TONES[tone], className)}>{children}</span>
}

/** A dot and a word. `live` breathes while something is running. */
export function Status({ tone = "neutral", live = false, children, className }: { tone?: Tone; live?: boolean; children: ReactNode; className?: string }) {
  return (
    <span className={cn("inline-flex items-center gap-2 whitespace-nowrap", className)}>
      <i aria-hidden="true" className={cn("size-2 shrink-0 rounded-full", DOTS[tone], "transition-colors", live && "ping")} />
      {children}
    </span>
  )
}
