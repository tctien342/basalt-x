import type { MeterPart } from "@/components/ui/meter"
import type { GpuReading } from "@/api/types"

/** What fills a card's memory, from the engine's figures. The rest is the engine's buffers once it names the model's own part, else unknown. */
export function vramParts(g: GpuReading, card: string): MeterPart[] {
  const p = g.vram_parts ?? {}, used = g.mem_used ?? 0
  const named: MeterPart[] = [
    { label: "Experts", value: p.experts ?? 0, className: card },
    { label: "Conversations", value: p.kv ?? 0, className: "bg-ember" },
    { label: "Model", value: p.model ?? 0, className: "bg-fg-2" },
    { label: "Draft", value: p.draft ?? 0, className: "bg-ram" },
    { label: "LoRA", value: p.lora ?? 0, className: "bg-read" },
  ]
  const known = named.reduce((n, x) => n + x.value, 0)
  if (!known) return [{ label: "Used", value: used, className: card }]
  return [...named, { label: p.model ? "Buffers" : "Other", value: Math.max(0, used - known), className: "bg-fg-3" }].filter((x) => x.value > 0)
}
