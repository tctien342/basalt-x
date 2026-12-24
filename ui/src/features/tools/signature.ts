/** What `def run(...)` of a tool takes, read from the code, and where that differs from the parameters beside it.
 * No parser of Python: what it cannot read it leaves alone. */
import { paramDraft, WANTS, type ParamDraft, type ParamType } from "./domain"

export interface Arg { name: string; /** Null: the code does not say. */ type: ParamType | null; optional: boolean; choices: string[] | null }
/** `any`: it takes other names too (**kwargs). `from`, `to`: where the arguments stand in the code. */
export interface Signature { args: Arg[]; any: boolean; /** All of it, the * and / too. */ list: string[]; from: number; to: number }

/** The pieces between the commas of what begins at `at`, without comments, and where its bracket closes. */
function pieces(code: string, at: number): { list: string[]; end: number } | null {
  const list: string[] = []
  let depth = 0, quote = "", now = ""
  for (let i = at; i < code.length; i++) {
    const c = code[i]
    if (quote) { now += c; if (c === "\\") now += code[++i] ?? ""; else if (c === quote) quote = ""; continue }
    if (c === "#") { while (i + 1 < code.length && code[i + 1] !== "\n") i++; continue }
    if (c === '"' || c === "'") quote = c
    else if ("([{".includes(c)) depth++
    else if (")]}".includes(c) && depth-- === 0) return { list: [...list, now].map((s) => s.trim()).filter(Boolean), end: i }
    else if (c === "," && !depth) { list.push(now); now = ""; continue }
    now += c
  }
  return null
}

const TYPES: Record<string, ParamType> = { str: "string", int: "integer", float: "number", bool: "boolean" }
function typeOf(said: string, value: string): Pick<Arg, "type" | "choices"> {
  const plain = said.replace(/^(?:typing\.)?Optional\[([\s\S]*)\]$/, "$1").split("|").map((s) => s.trim()).filter((s) => s && s !== "None").join("|")
  if (TYPES[plain]) return { type: TYPES[plain], choices: null }
  const literal = /^(?:typing\.)?Literal\[([\s\S]*)\]$/.exec(plain), given = literal ? pieces(`${literal[1]})`, 0)?.list ?? [] : []
  if (given.length) {
    if (given.every((s) => /^(['"]).*\1$/.test(s))) return { type: "string", choices: given.map((s) => s.slice(1, -1)) }
    if (given.every((s) => /^-?\d+$/.test(s))) return { type: "integer", choices: given }
  }
  if (said) return { type: null, choices: null }
  return { type: /^(True|False)$/.test(value) ? "boolean" : /^-?\d+$/.test(value) ? "integer" : /^-?\d*\.\d+$/.test(value) ? "number" : /^['"]/.test(value) ? "string" : null, choices: null }
}

/** Null while there is no `def run(...)` that can be read. */
export function signatureOf(code: string): Signature | null {
  const at = [...code.matchAll(/^def\s+run\s*\(/gm)].at(-1)
  if (!at) return null
  const from = at.index + at[0].length, got = pieces(code, from)
  if (!got) return null
  const args = got.list.flatMap((text): Arg[] => {
    const m = /^([A-Za-z_]\w*)\s*(?::([^=]*(?:\[[\s\S]*\][^=]*)?))?(?:=([\s\S]*))?$/.exec(text)
    return m ? [{ name: m[1], ...typeOf((m[2] ?? "").trim(), (m[3] ?? "").trim()), optional: m[3] !== undefined }] : []
  })
  return { args, any: got.list.some((s) => s.startsWith("**")), list: got.list, from, to: got.end }
}

/** `wrong`: a call can fail by it. */
export interface Drift { text: string; wrong: boolean }
export function driftOf(sig: Signature | null, params: readonly ParamDraft[]): Drift[] {
  if (!sig) return []
  const list = params.map((p) => ({ ...p, name: p.name.trim() })).filter((p) => p.name)
  return [
    ...sig.args.flatMap((a): Drift[] => {
      const p = list.find((x) => x.name === a.name)
      if (!p) return [a.optional ? { text: `The code also takes ${a.name}, which the model cannot set.`, wrong: false } : { text: `The code needs ${a.name}, which is not in this list.`, wrong: true }]
      if (a.type && a.type !== p.type && !(a.type === "number" && p.type === "integer")) return [{ text: `${a.name} is ${WANTS[p.type]} here and ${WANTS[a.type]} in the code.`, wrong: true }]
      return !p.required && !a.optional ? [{ text: `${a.name} may be left out here, but the code needs it.`, wrong: true }] : []
    }),
    ...(sig.any ? [] : list.filter((p) => !sig.args.some((a) => a.name === p.name)).map((p) => ({ text: `The code does not take ${p.name}.`, wrong: true }))),
  ]
}

/** The list as the code has it; what was said about a parameter stays. */
export const fromCode = (sig: Signature, params: readonly ParamDraft[]): ParamDraft[] => sig.args.map((a) => {
  const was = params.find((p) => p.name.trim() === a.name), type = a.type ?? was?.type ?? "string"
  return { ...(was ?? paramDraft({ name: a.name, about: "" })), type, required: !a.optional || !!was?.required, choices: a.choices?.join(", ") ?? (was?.type === type ? was.choices : "") }
})
const PYTHON: Record<ParamType, string> = { string: "str", integer: "int", number: "float", boolean: "bool" }
/** Those that `run` does not take yet. */
export const missingIn = (sig: Signature, params: readonly ParamDraft[]): ParamDraft[] => (sig.any ? [] : params.filter((p) => p.name.trim() && !sig.args.some((a) => a.name === p.name.trim())))
/** The code with these written into `def run(...)`: needed ones first, the others behind all that stand by their place, as Python wants it. */
export function intoCode(code: string, sig: Signature, params: readonly ParamDraft[]): string {
  const fresh = missingIn(sig, params), star = sig.list.findIndex((s) => s.startsWith("*")), at = star < 0 ? sig.list.length : star
  const needed = fresh.filter((p) => p.required).map((p) => `${p.name.trim()}: ${PYTHON[p.type]}`), rest = fresh.filter((p) => !p.required).map((p) => `${p.name.trim()}: ${PYTHON[p.type]} | None = None`)
  return code.slice(0, sig.from) + [...needed, ...sig.list.slice(0, at), ...rest, ...sig.list.slice(at)].join(", ") + code.slice(sig.to)
}
