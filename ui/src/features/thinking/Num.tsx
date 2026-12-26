import { useState, type ComponentProps } from "react"
import { cn } from "cn"

import { Input } from "@/components/ui/fields"

/** A whole number that may be empty while it is typed. `lazy`: it is taken when the field is left or on Enter, for a number that moves others. */
export function Num({ value, onValue, lazy = false, className, ...props }: Omit<ComponentProps<typeof Input>, "value" | "onChange"> & { value: number; onValue(v: number): void; lazy?: boolean }) {
  const [text, setText] = useState<string | null>(null)
  const take = (t: string) => { const v = Number(t); if (t.trim() && Number.isFinite(v)) onValue(v); else if (!lazy) onValue(0) }
  return (
    <Input {...props} inputMode="numeric" autoComplete="off" className={cn("num", className)} value={text ?? String(value)} onChange={(e) => { setText(e.target.value); if (!lazy) take(e.target.value) }}
      onBlur={() => { if (lazy && text !== null) take(text); setText(null) }}
      onKeyDown={(e) => {
        const step = e.key === "ArrowUp" ? 1 : e.key === "ArrowDown" ? -1 : 0
        if (e.key === "Enter" && lazy && text !== null) { e.preventDefault(); take(text); setText(null) }
        else if (step && lazy) { e.preventDefault(); setText(null); onValue(value + step) }
      }} />
  )
}
