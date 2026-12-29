/** An own skill as the studio edits and sends it, and what is wrong with it (the server's rules: `serve/skills.py`). No React here. */
import { ASYNC, KINDS, LIMITS, type Kind } from "@/features/tools/domain"
import { diffLines, type Line } from "@/features/script/domain"
import type { AliasRow, Skill } from "./domain"

export type RunKind = "none" | Kind
export const RUN_LIMITS = ["timeout_s", "memory_mib", "cpus"] as const
export type RunLimit = (typeof RUN_LIMITS)[number]
export interface SkillFile { path: string; text: string }
export interface SkillDraft { name: string; description: string; /** SKILL.md without its frontmatter. */ body: string; files: SkillFile[]; run: RunKind; /** The variables its commands get, by name. */ env: string[]; async: boolean; /** As typed; empty: none. */ limits: Record<RunLimit, string> }
/** An own skill read alone: with its texts. */
export type OwnSkill = Skill & { body: string; texts: Record<string, string>; rev: number; env?: string[] }
export interface SkillTried { ok: boolean; exit: number | null; output: string; errors: string; error: string | null; ms: number; cut: number; /** What the server says of the run, such as where it can write. */ note?: string }

export const MD = "SKILL.md", DESCRIPTION_MAX = 200, NEW = "new"

export const RUN_NAMES: Record<RunKind, string> = { none: "Nothing runs", sandbox: KINDS.sandbox.name, net: KINDS.net.name, system: KINDS.system.name }
export const runReach = (kind: RunKind, user: string): string => ({
  none: "The model reads the files. It cannot run any of them.",
  sandbox: "Commands run with no network and none of the machine's data: only its programs and the skill's files.",
  net: "Commands run with the internet and the local network, but none of the machine's data: only its programs and the skill's files.",
  system: `Commands run on the machine as the user ${user}: its programs, the network and every file that user may read.`,
})[kind]

const SCRIPT = `import sys

text = " ".join(sys.argv[1:])
print(f"words: {len(text.split())}, lines: {len(text.splitlines())}, characters: {len(text)}")
`
const BODY = `# Text statistics

## When to use it
The user asks how long a text is, or needs an exact count of its words, lines or characters.

## How
Run the script with the text as its argument:

\`\`\`
python scripts/stats.py "the text"
\`\`\`

It prints the counts. Report them as they are.
`
/** The command that "Try" begins with on a new skill. */
export const TEMPLATE_COMMAND = 'python scripts/stats.py "one two three"'
/** A small skill that works as it is. `taken`: the names of the others. */
export function template(taken: readonly string[]): SkillDraft {
  let name = "text-stats"
  for (let n = 2; taken.includes(name); n++) name = `text-stats-${n}`
  return {
    name, description: "Use when the user asks how long a text is: counts its words, lines and characters.", body: BODY, files: [{ path: "scripts/stats.py", text: SCRIPT }],
    run: "sandbox", env: [], async: false, limits: { timeout_s: "", memory_mib: "", cpus: "" },
  }
}

export const draftOf = (s: OwnSkill): SkillDraft => ({
  name: s.name ?? s.id, description: s.description ?? "", body: s.body,
  files: Object.keys(s.texts).sort().map((path) => ({ path, text: s.texts[path] })),
  run: s.run ?? "none", env: s.env ?? [], async: s.async ?? false, limits: { timeout_s: String(s.timeout_s ?? ""), memory_mib: String(s.memory_mib ?? ""), cpus: String(s.cpus ?? "") },
})

/** A number as typed; a text that is none stays one, for the server to refuse. */
const limit = (text: string): number | string | null => (!text.trim() ? null : Number.isFinite(Number(text)) ? Number(text) : text)
/** The run's part of what is sent, the same for a save and a try. */
export const settingsOf = (d: SkillDraft) => ({ run: d.run, env: d.env, async: d.async, timeout_s: limit(d.limits.timeout_s), memory_mib: limit(d.limits.memory_mib), cpus: limit(d.limits.cpus) })
/** What a save sends: all of the skill. */
export const bodyOf = (d: SkillDraft) => ({
  name: d.name.trim(), description: d.description.trim(), body: d.body,
  files: Object.fromEntries([...d.files].sort((a, b) => a.path.localeCompare(b.path)).map((f) => [f.path, f.text])), ...settingsOf(d),
})
export const tryBody = (d: SkillDraft, command: string) => ({ command, ...bodyOf(d) })
export const sameDraft = (a: SkillDraft, b: SkillDraft): boolean => JSON.stringify(bodyOf(a)) === JSON.stringify(bodyOf(b))

/** What is wrong with the path of a file; "" when nothing is. `others`: the paths of the other files. */
export function pathError(path: string, others: readonly string[]): string {
  const parts = path.split("/")
  if (!path) return "Give the file a name, such as scripts/report.py."
  if (path.startsWith("/") || path.includes("\\") || parts.some((p) => p === "" || p === "." || p === "..")) return "A path inside the skill, without .. and with / between folders."
  if (path === MD) return "There is a SKILL.md already."
  if (others.includes(path)) return "There is a file with this name already."
  if (others.some((o) => o.startsWith(`${path}/`) || path.startsWith(`${o}/`))) return "A folder of the path is a file."
  if (new TextEncoder().encode(path).length > 200) return "At most 200 bytes."
  return /\.[A-Za-z0-9]+$|(^|\/)(Makefile|Dockerfile)$/i.test(path) ? "" : "A text file needs an ending, such as .py, .sh or .md."
}

/** By field, as the server names them: `name`, `description`, `body`, `files`, `file:<path>`, `run`, a limit. */
export type Problems = Record<string, string>
export function problems(d: SkillDraft, taken: readonly string[]): Problems {
  const out: Problems = {}, name = d.name.trim(), description = d.description.trim()
  if (!/^[a-z0-9][a-z0-9-]{0,63}$/.test(name)) out.name = "1 to 64 small letters, digits and -, with a letter or digit first."
  else if (name === NEW || taken.includes(name)) out.name = "There is a skill with this name already."
  if (!description) out.description = "The model reads it to know when to load the skill."
  else if (description.length > DESCRIPTION_MAX) out.description = `At most ${DESCRIPTION_MAX} characters.`
  for (const k of RUN_LIMITS) {
    const text = d.limits[k].trim(), { least, whole } = LIMITS[k]
    if (d.run !== "none" && text && !((whole ? /^\d+$/ : /^\d*\.?\d+$/).test(text) && Number(text) >= least)) out[k] = `${whole ? "A whole number" : "A number"} from ${least}, or empty.`
  }
  return out
}

/** The tab of the file list that a problem belongs to; null for a field. */
export const fileOfProblem = (key: string): string | null => (key === "body" || key === "files" ? MD : key.startsWith("file:") ? key.slice(5) : null)

type Attached = AliasRow["skills"][number]
const idOf = (s: Attached): string => (typeof s === "string" ? s : s.id)
/** The skills of an alias with `id` in or out; what was there keeps its form. */
export function withSkill(skills: readonly Attached[], id: string, on: boolean): Attached[] {
  const rest = skills.filter((s) => idOf(s) !== id)
  return on ? (rest.length === skills.length ? [...skills, id] : [...skills]) : rest
}
export const hasSkill = (skills: readonly Attached[], id: string): boolean => skills.some((s) => idOf(s) === id)

/** The text of a file, SKILL.md without its frontmatter among them; undefined: there is none. */
export const textOf = (d: SkillDraft, path: string): string | undefined => (path === MD ? d.body : d.files.find((f) => f.path === path)?.text)
/** The draft with this text in that file, null to take the file away. */
export const withText = (d: SkillDraft, path: string, text: string | null): SkillDraft => path === MD ? { ...d, body: (text ?? "").replace(/^---\n[\s\S]*?\n---\n+/, "") }
  : { ...d, files: text === null ? d.files.filter((f) => f.path !== path) : d.files.some((f) => f.path === path) ? d.files.map((f) => (f.path === path ? { path, text } : f)) : [...d.files, { path, text }] }
export const limitsOf = (d: SkillDraft): string => RUN_LIMITS.filter((k) => d.limits[k].trim()).map((k) => `${d.limits[k].trim()} ${LIMITS[k].short}`).join(", ") || "none"
/** What is different, field by field and file by file. */
export function differences(from: SkillDraft, to: SkillDraft): { label: string; lines: Line[] }[] {
  const paths = [...new Set([...from.files, ...to.files].map((f) => f.path))].sort()
  const of = (d: SkillDraft): [string, string][] => [["Name", d.name.trim()], ["Description", d.description.trim()], ["Running", RUN_NAMES[d.run]], ["Limits", limitsOf(d)], [ASYNC.name, d.async ? "on" : "off"], ["Variables", d.env.join(", ") || "none"], ...[MD, ...paths].map((p): [string, string] => [p, textOf(d, p) ?? ""])]
  const b = of(to)
  return of(from).flatMap(([label, was], i) => { const now = b[i][1]; return was === now ? [] : [{ label, lines: diffLines(was, now).filter((l) => !(l.mark === "-" && !was) && !(l.mark === "+" && !now)) }] })
}

export interface Entry { name: string; path: string; /** Of a folder. */ inside?: Entry[] }
/** The files as folders: SKILL.md, then folders, then files, each by name. */
export function treeOf(paths: readonly string[]): Entry[] {
  const top: Entry[] = []
  for (const path of paths) {
    const parts = path.split("/")
    let level = top
    parts.forEach((name, i) => {
      if (i === parts.length - 1) return void level.push({ name, path })
      const at = parts.slice(0, i + 1).join("/")
      let folder = level.find((e) => e.inside && e.path === at)
      if (!folder) level.push((folder = { name, path: at, inside: [] }))
      level = folder.inside!
    })
  }
  const sort = (list: Entry[]): Entry[] => list.map((e) => (e.inside ? { ...e, inside: sort(e.inside) } : e))
    .sort((a, b) => Number(b.path === MD) - Number(a.path === MD) || Number(!!b.inside) - Number(!!a.inside) || a.name.localeCompare(b.name))
  return sort(top)
}
