import { useState } from "react"
import { cn } from "cn"

import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/fields"
import { clampWeight, MAX_WEIGHT, weightText } from "./domain"

/** A strength: a slider and a number, with the way back to `usual`, the default. `onCommit`: the value is settled (the slider let go, a key up, the box left). */
export function Strength({ id, value, usual, max = MAX_WEIGHT, onChange, onCommit, className }: {
  id: string; value: number; usual: number; max?: number; onChange(v: number): void; onCommit?(v: number): void; className?: string
}) {
  const clamp = (v: number) => Math.min(max, clampWeight(v)), settle = () => onCommit?.(value)
  // The box keeps what is being typed ("0.", "") and settles on leaving it.
  const [typing, setTyping] = useState<string | null>(null)
  return (
    <div className={cn("flex flex-wrap items-center gap-x-3 gap-y-1", className)}>
      <span className="text-sm text-fg-2">Strength</span>
      <input type="range" aria-label={`Strength of ${id}`} min="0" max="2" step="0.05" value={Math.min(2, value)} onChange={(e) => { setTyping(null); onChange(clamp(Number(e.target.value))) }} onPointerUp={settle} onKeyUp={settle} onBlur={settle} className="h-7 w-40 min-w-24 flex-1 accent-fg sm:max-w-64" />
      <Input type="number" aria-label={`Strength of ${id}, number`} min="0" max={max} step="0.05" value={typing ?? weightText(value)} className="num h-7.5 w-20 px-2"
        onChange={(e) => { setTyping(e.target.value); const v = Number.parseFloat(e.target.value); if (Number.isFinite(v)) onChange(clamp(v)) }} onBlur={() => { setTyping(null); settle() }} onKeyDown={(e) => { if (e.key === "Enter") settle() }} />
      {value === usual ? <span className="text-sm text-fg-3">Default value</span> : <Button variant="ghost" size="sm" onClick={() => { setTyping(null); onChange(usual); onCommit?.(usual) }}>Use default {weightText(usual)}</Button>}
    </div>
  )
}
