/** Searching a list by hand, the same everywhere: case and marks make no difference ("tieng viet" finds "Tiếng Việt"), and every word has to be there, in any order. */
export const plain = (s: string): string => s.normalize("NFD").replace(/\p{M}/gu, "").replace(/đ/gi, "d").toLowerCase()

/** What was typed, by list: it is there again when one opens a row and comes back (`components/ui/find.tsx`). */
export const kept = new Map<string, string>()

export type Texts = readonly (string | null | undefined | false)[]
/** Whether these texts of a row have every word. Without a word all rows do. */
export function finder(query: string): (texts: Texts) => boolean {
  const words = plain(query).split(/\s+/).filter(Boolean)
  return (texts) => { if (!words.length) return true; const text = plain(texts.filter(Boolean).join("\n")); return words.every((w) => text.includes(w)) }
}
