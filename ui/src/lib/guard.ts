/** The device guard in words: what it holds, at which temperature, and how much the engine rests for it. */
import type { GuardDevice, MetricsHardware } from "@/api/types"
import type { Frame } from "@/app/engine"

export const guarding = (hw: MetricsHardware | null | undefined): GuardDevice[] => (hw?.guard ?? []).filter((d) => d.rest > 0)
/** The part of its time the device is kept from working: a rest of 100 % of the work is half of the time. */
export const heldBack = (d: GuardDevice): number => d.rest / (100 + d.rest)
/** How far the picture closes its shield, 0..1: nothing without a rest, a first edge as it begins, whole at a third of the time. */
export const wall = (hw: MetricsHardware | null | undefined): number => { const all = guarding(hw); return all.length ? 0.1 + 0.9 * Math.min(1, Math.max(...all.map(heldBack)) * 3) : 0 }

const NAMES = { gpu: "Card", cpu: "Processor", ram: "RAM of processor", ssd: "SSD" } as const
export const deviceName = (d: GuardDevice, f: Frame | null): string => {
  const card = d.kind === "gpu" ? f?.hardware_static?.gpus?.[(f.hardware?.gpus ?? []).findIndex((g) => g.index === d.index)]?.name?.replace(/^NVIDIA (GeForce )?/, "") : undefined
  return `${NAMES[d.kind]} ${d.kind === "gpu" ? d.index : d.index + 1}${card ? `, ${card}` : ""}`
}
export const guardText = (d: GuardDevice): string => `Rests ${Math.max(1, Math.round(heldBack(d) * 100))}% of the time`
/** Where its temperature comes from. */
export function holdFrom(d: GuardDevice): string {
  if (d.mode === "off") return "Not guarded."
  const alarm = d.learnt !== null ? `It was seen to slow down at ${d.learnt} °C.` : d.alarm !== null ? `It says itself that ${d.alarm} °C is its limit.` : "It does not say where its limit is."
  return `${d.hold === null ? "Not held." : `Held below ${d.hold} °C.`} ${alarm}`
}
