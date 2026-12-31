/** What a text of a client or a tool is: JSON, a difference, a command, a file in its language, or words; and where a file was left out of it. No React. */
import { argsOf } from "./trace"

const LANGS: Record<string, string> = {
  py: "python", js: "javascript", mjs: "javascript", cjs: "javascript", jsx: "javascript", ts: "typescript", tsx: "typescript", sh: "bash", bash: "bash", c: "c", h: "cpp", hpp: "cpp", cc: "cpp", cpp: "cpp", cu: "cpp", cs: "csharp", go: "go", rs: "rust", java: "java",
  kt: "kotlin", swift: "swift", rb: "ruby", php: "php", lua: "lua", sql: "sql", json: "json", jsonl: "json", yaml: "yaml", yml: "yaml", toml: "ini", ini: "ini", xml: "xml", html: "xml", svg: "xml", vue: "xml", css: "css", scss: "scss", md: "markdown", diff: "diff", patch: "diff", cmake: "cmake", dart: "dart", scala: "scala",
}
const NAMES: Record<string, string> = { bash: "Shell", json: "JSON", python: "Python", javascript: "JavaScript", typescript: "TypeScript", cpp: "C++", csharp: "C#", xml: "HTML", css: "CSS", scss: "SCSS", sql: "SQL", yaml: "YAML", ini: "Settings", php: "PHP" }
export const langName = (lang: string): string => (lang ? NAMES[lang] ?? lang[0].toUpperCase() + lang.slice(1) : "")
export const langOf = (path: unknown): string => (typeof path === "string" ? LANGS[/\.(\w+)$/.exec(path)?.[1].toLowerCase() ?? ""] ?? "" : "")

export interface Piece { text: string; /** "" for plain text. */ lang: string }
const DIFF = /^(?:diff --git |Index: |--- \S.*\n\+\+\+ |@@ -\d|\*\*\* Begin Patch)/
/** Longer than this it is not read as JSON: that would hold the page. */
const MOST = 400_000
/** `lang`: what the call says of it, for a text that does not show by itself what it is. */
export function readAs(text: string, lang = ""): Piece {
  if (DIFF.test(text.trimStart().slice(0, 2000))) return { text, lang: "diff" }
  if (/^\s*[[{]/.test(text) && text.length < MOST) {
    try { const v: unknown = JSON.parse(text); if (v && typeof v === "object") return { text: JSON.stringify(v, null, 2), lang: "json" } } catch { /* it only looked like it */ }
  }
  return { text, lang }
}

const pathOf = (args: Record<string, unknown>) => args.file_path ?? args.path ?? args.filePath ?? args.filename ?? args.file
const inner = (raw: string) => { const args = argsOf(raw); return args && args.args && typeof args.args === "object" && !Array.isArray(args.args) ? (args.args as Record<string, unknown>) : args }
/** The language of what a call gives back: that of the file it reads. */
export function givesBack(raw: string): string {
  const args = inner(raw)
  return args && !("content" in args || "command" in args || "cmd" in args || "pattern" in args) ? langOf(pathOf(args)) : ""
}

const marked = (sign: string, text: string) => text.split("\n").map((l) => sign + l).join("\n")
/** What a tool was given: short values as they are, and commands, files and changes each as what they are. */
export function givenOf(name: string, raw: string): { short: [string, string][]; long: (Piece & { label: string })[] } | null {
  const args = inner(raw)
  if (!args) return null
  const short: [string, string][] = [], long: (Piece & { label: string })[] = [], lang = langOf(pathOf(args)), rest = { ...args }
  const was = ["old_string", "old_str", "oldText"].find((k) => typeof args[k] === "string"), now = ["new_string", "new_str", "newText"].find((k) => typeof args[k] === "string")
  if (was && now) { long.push({ label: "Change", lang: "diff", text: [args[was] ? marked("-", args[was] as string) : "", args[now] ? marked("+", args[now] as string) : ""].filter(Boolean).join("\n") }); delete rest[was]; delete rest[now] }
  for (const [k, v] of Object.entries(rest)) {
    const text = typeof v === "string" ? v : JSON.stringify(v, null, typeof v === "object" ? 2 : 0) ?? "", is = k === "command" || k === "cmd" || k === "script" ? "bash" : k === "code" ? lang || (/py/i.test(name) ? "python" : "") : k === "content" || k === "file_text" || k === "new_source" ? lang : ""
    if (is || text.includes("\n") || text.length > 90) { const read = readAs(text, is); long.push({ label: k, ...read, lang: read.lang || is }) } else short.push([k, text])
  }
  return { short, long }
}

/** A file that the server left out of a text: what kind it was, and how big. */
export interface Gone { kind: string; size: string }
const NOTE = /!?\[[^\]\n]*\]\(([a-z]+\/[\w.+-]+),(\d+)KB\)|\[([a-z]+\/[\w.+-]+), ([\d,]+) KB\]|^\[(image|input_image|file|input_file|document|audio|input_audio|video)\]$/gm
/** The text with the places of its files (serve/request_log.py `text_only`, serve/talks.py `fresh`). */
export function withoutFiles(text: string): (string | Gone)[] {
  if (!text.includes("[")) return [text]
  const out: (string | Gone)[] = []
  let at = 0
  for (const m of text.matchAll(NOTE)) {
    const before = text.slice(at, m.index)
    if (before.trim()) out.push(before)
    out.push({ kind: (m[1] ?? m[3] ?? m[5]).replace("input_", ""), size: m[2] ?? m[4] ?? "" })
    at = m.index + m[0].length
  }
  const rest = text.slice(at)
  if (rest.trim() || !out.length) out.push(rest)
  return out
}

/** The start of a long text, up to the end of a line where there is one near. */
export function startOf(text: string, most: number): string {
  if (text.length <= most * 1.25) return text
  const line = text.lastIndexOf("\n", most)
  return text.slice(0, line > most * 0.6 ? line : most)
}
/** A long text in pieces of whole lines, so that only those in view need to be drawn. */
export function sheets(text: string, lines = 80): string[] {
  const out: string[] = []
  let from = 0, n = 0
  for (let at = text.indexOf("\n"); at >= 0; at = text.indexOf("\n", at + 1)) if (++n === lines || at - from > 8000) { out.push(text.slice(from, at)); from = at + 1; n = 0 }
  out.push(text.slice(from))
  return out
}
