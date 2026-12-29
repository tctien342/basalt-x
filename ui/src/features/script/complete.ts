/** What the code editor of the Skill studio offers beside the words of the language: the files of the skill, the modules and programs a run has. No editor here. */
import type { RunKind, SkillFile } from "@/features/models/skillDraft"

export interface Offer { label: string; type: "file" | "module" | "command" | "section"; detail?: string }
export interface Around { files: readonly SkillFile[]; run: RunKind }

const STDLIB = "argparse base64 collections csv dataclasses datetime decimal functools glob hashlib html io itertools json math os pathlib random re shutil sqlite3 statistics string subprocess sys tempfile textwrap time typing unicodedata urllib.parse urllib.request uuid xml.etree.ElementTree zipfile zoneinfo".split(" ")
const JAIL = ["numpy", "sympy", "mpmath"], NET = [...JAIL, "requests", "httpx", "bs4", "lxml", "trafilatura", "yaml"]
const MODULES: Record<RunKind, string[]> = { none: [], sandbox: JAIL, net: NET, system: [] }
const PROGRAMS: Record<RunKind, string[]> = { none: [], sandbox: ["python"], net: "python uv uvx fetch curl git jq rg ffmpeg node npx bun".split(" "), system: ["python"] }
const SECTIONS = ["## When to use it", "## Steps", "## Scripts", "## Example", "## When something fails"]

/** How a script is called from the skill's folder; "" when it is none. */
export function commandOf(path: string): string {
  const by = ({ py: "python", sh: "bash", js: "node", mjs: "node", cjs: "node", ts: "bun" } as Record<string, string>)[path.split(".").at(-1)!.toLowerCase()]
  return by && path.includes(".") ? `${by} ${/[^\w./-]/.test(path) ? `'${path.replaceAll("'", "'\\''")}'` : path}` : ""
}
/** What a new file begins with: the line that the model reads of a script before it opens it. */
export const starter = (path: string): string => (/\.py$/i.test(path) ? '"""What it does, in one line. The model reads this line to choose the script."""\n' : /\.sh$/i.test(path) ? "# What it does, in one line. The model reads this line to choose the script.\n" : "")

/** What fits after `line`, the text before the cursor in the file `path`; `from`: where in it the word begins. */
export function offers(path: string, line: string, { files, run }: Around): { from: number; options: Offer[] } | null {
  const end = path.split(".").at(-1)!.toLowerCase(), markdown = end === "md" || end === "markdown", shell = end === "sh" || end === "bash"
  const at = (word: string, options: Offer[]) => (options.length ? { from: line.length - word.length, options } : null)
  const paths = files.filter((f) => f.path !== path).map((f): Offer => ({ label: f.path, type: "file" }))
  if (end === "py") {
    const module = /^\s*(?:from|import)\s+(?:[\w.]+\s*,\s*)*([\w.]*)$/.exec(line)
    if (module) {
      const folder = path.slice(0, path.lastIndexOf("/") + 1)
      const beside = files.flatMap((f) => { const name = f.path.startsWith(folder) ? /^([A-Za-z_]\w*)\.py$/.exec(f.path.slice(folder.length))?.[1] : undefined; return name && f.path !== path ? [name] : [] })
      return at(module[1], [...beside.map((label): Offer => ({ label, type: "module", detail: "this skill" })), ...MODULES[run].map((label): Offer => ({ label, type: "module", detail: "installed" })), ...STDLIB.map((label): Offer => ({ label, type: "module" }))])
    }
    const quoted = /["']([\w./-]+)$/.exec(line)
    return quoted ? at(quoted[1], paths) : null
  }
  if (!markdown && !shell) return null
  if (markdown && /^#[# \w]*$/.test(line)) return at(line, SECTIONS.map((label) => ({ label, type: "section" })))
  const first = (markdown ? /(?:^\s*|`)([\w./-]+)$/ : /(?:^|[|;&(])\s*([\w./-]+)$/).exec(line)
  if (first) return at(first[1], [...paths, ...files.flatMap((f): Offer[] => { const label = commandOf(f.path); return label ? [{ label, type: "command" }] : [] }), ...(shell ? PROGRAMS[run].map((label): Offer => ({ label, type: "command" })) : [])])
  const word = /[\w./-]+$/.exec(line)?.[0]
  return word && (shell || word.includes("/")) ? at(word, paths) : null
}
