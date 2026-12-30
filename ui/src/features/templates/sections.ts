/** The docs of the server's (docs/chat-templates.md) cut into sections, to search them and to open one at a word. */
export type Bit = { text: string } | { code: string; lang: string; /** A template from its first to its last line. */ whole: boolean }
export interface Section { id: string; title: string; depth: number; bits: Bit[]; /** All of it, to search in. */ plain: string }

export function sectionsOf(markdown: string): Section[] {
  const out: Section[] = [], ids = new Set<string>()
  let bits: Bit[] = [], text: string[] = [], fence: { lang: string; whole: boolean; mark: string; lines: string[] } | null = null
  const flush = () => { if (text.join("").trim()) bits.push({ text: text.join("\n") }); text = [] }
  const begin = (title: string, depth: number) => {
    flush()
    let id = title.toLowerCase().replace(/[^\p{L}\p{N}]+/gu, "-").replace(/^-|-$/g, "") || "top"
    while (ids.has(id)) id += "-2"
    ids.add(id); bits = []; out.push({ id, title: title.replaceAll("`", ""), depth, bits, plain: title })
  }
  for (const line of markdown.split("\n")) {
    const mark = /^\s*(```+|~~~+)\s*([\w-]*)\s*(.*)$/.exec(line), last = out.at(-1)
    const head = fence ? null : /^(#{1,4})\s+(.+?)\s*#*$/.exec(line)
    if (last && !head) last.plain += `\n${line}`
    if (fence) { if (mark && mark[1].startsWith(fence.mark) && !mark[2]) { bits.push({ code: fence.lines.join("\n"), lang: fence.lang, whole: fence.whole }); fence = null } else fence.lines.push(line); continue }
    if (mark) { flush(); fence = { lang: mark[2], whole: /\btemplate\b/.test(mark[3]), mark: mark[1], lines: [] }; continue }
    if (head) begin(head[2], head[1].length)
    else { if (!out.length) begin("About templates", 1); text.push(line) }
  }
  if (fence) bits.push({ code: fence.lines.join("\n"), lang: fence.lang, whole: fence.whole })
  flush()
  return out.filter((s) => s.bits.length || s.depth > 1)
}
const plain = (s: string) => s.normalize("NFD").replace(/\p{M}/gu, "").toLowerCase()
/** Those with every word that is looked for, those that have them in their title first. */
export function searched(sections: readonly Section[], query: string): Section[] {
  const words = plain(query).split(/\s+/).filter(Boolean)
  if (!words.length) return [...sections]
  const has = (text: string) => { const t = plain(text); return words.every((w) => t.includes(w)) }
  return sections.filter((s) => has(s.plain)).sort((a, b) => Number(has(b.title)) - Number(has(a.title)))
}
const ofCheck = (s: Section) => s.plain.startsWith("Check `")
/** The section about a word: the one that has it in its title, else the first that has it between backticks. `check tools` is the check of that name: a word of the
 *  template can be called the same, so the sections of the checks answer for nothing else. */
export function sectionFor(sections: readonly Section[], word: string): Section | null {
  if (!word) return null
  const check = /^check (.+)$/.exec(word)?.[1]
  if (check) return sections.find((s) => s.plain.startsWith(`Check \`${check}\``)) ?? sectionFor(sections, check)
  sections = sections.filter((s) => !ofCheck(s))
  const code = `\`${word}\``
  return sections.find((s) => s.plain.split("\n", 1)[0].includes(code)) ?? sections.find((s) => s.plain.includes(code)) ?? sections.find((s) => s.bits.some((b) => "text" in b && [...b.text.matchAll(/`([^`]+)`/g)].some((m) => m[1].split(/[^\w<>|/]+/).includes(word)))) ?? null
}
