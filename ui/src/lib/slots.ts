/** The colours that tell the slots apart (index.css `--s0`…): their wind in the picture, their lines, their mark. A slot past the last takes them again from the first.
 * The slot that is kept for the engine's own decisions (`system`) has one of its own, `--sys`. */
export const SLOT_KEYS = ["s0", "s1", "s2", "s3", "s4", "s5"] as const
export const SYSTEM_KEY = "sys"
const BG = ["bg-s0", "bg-s1", "bg-s2", "bg-s3", "bg-s4", "bg-s5"]

export const slotKey = (i: number, system = false): string => (system ? SYSTEM_KEY : SLOT_KEYS[i % SLOT_KEYS.length])
export const slotBg = (i: number, system = false): string => (system ? "bg-sys" : BG[i % BG.length])
export const slotColor = (i: number, system = false): string => `var(--${slotKey(i, system)})`
export const slotName = (i: number, system = false): string => (system ? "System" : `Slot ${i + 1}`)
