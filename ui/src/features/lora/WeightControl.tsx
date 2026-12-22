/**
 * The adapter-weight control (DESIGN.md §7 forms mapping): a range input
 * (0–2, step 0.05) paired with a numeric box (0–4, step 0.05). The two stay
 * in sync with the vanilla aliases.js semantics — the range always shows the
 * clamped value capped at 2; the numeric box rewrites itself only when the
 * clamp changed what the user typed (so "3.25" survives typing, "9" becomes
 * "4"); every commit goes through onChange with the clamped number.
 */

import { useRef } from "react"

import { t } from "@/lib/strings"

import { clampWeight, weightText } from "./weights"

export interface WeightControlProps {
  adapterId: string
  weight: number
  disabled?: boolean
  onChange(weight: number): void
}

export function WeightControl({ adapterId, weight, disabled = false, onChange }: WeightControlProps) {
  const rangeRef = useRef<HTMLInputElement>(null)
  const numRef = useRef<HTMLInputElement>(null)
  const w = Number.isFinite(weight) ? weight : 1
  const label = t("aliases.weight", { id: adapterId })

  /** The range commits: the numeric box mirrors the clamped value. */
  const commitFromRange = () => {
    const cw = clampWeight(parseFloat(rangeRef.current?.value ?? ""))
    if (numRef.current) numRef.current.value = weightText(cw)
    onChange(cw)
  }

  /** The numeric box commits: rewrite only when the clamp changed the text. */
  const commitFromNumber = (rewrite: boolean) => {
    const input = numRef.current
    if (!input) return
    const v = parseFloat(input.value)
    if (!Number.isFinite(v)) return
    const cw = clampWeight(v)
    if (rewrite || cw !== v) input.value = weightText(cw)
    if (rangeRef.current) rangeRef.current.value = String(Math.min(2, cw))
    onChange(cw)
  }

  return (
    <span className="inline-flex items-center gap-1.5">
      <span aria-hidden="true" className="font-mono text-[11px] text-fg-3">
        ×
      </span>
      <input
        ref={rangeRef}
        type="range"
        min={0}
        max={2}
        step={0.05}
        defaultValue={String(Math.min(2, w))}
        disabled={disabled}
        aria-label={label}
        onInput={commitFromRange}
        className="h-1 w-24 cursor-pointer accent-accent disabled:cursor-default disabled:opacity-50"
      />
      <input
        ref={numRef}
        type="number"
        min={0}
        max={4}
        step={0.05}
        defaultValue={weightText(w)}
        disabled={disabled}
        aria-label={label}
        onInput={() => commitFromNumber(false)}
        onChange={() => commitFromNumber(true)}
        className="tnum h-6 w-16 rounded-[4px] border border-border-line bg-surface-2 px-1.5 text-right font-mono text-[11px] text-fg outline-none focus-visible:border-accent/60 disabled:opacity-50"
      />
    </span>
  )
}
