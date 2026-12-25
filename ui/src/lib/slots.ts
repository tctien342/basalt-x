/** The colours that tell the slots apart (index.css `--s0`…): their wind in the picture, their lines, their mark. A slot past the last takes them again from the first. */
export const SLOT_KEYS = ["s0", "s1", "s2", "s3", "s4", "s5"] as const
const BG = ["bg-s0", "bg-s1", "bg-s2", "bg-s3", "bg-s4", "bg-s5"]

export const slotKey = (i: number): string => SLOT_KEYS[i % SLOT_KEYS.length]
export const slotBg = (i: number): string => BG[i % BG.length]
export const slotColor = (i: number): string => `var(--${slotKey(i)})`
