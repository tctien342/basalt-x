/** The server's side of the Tools page, made up from the contract of /v1/tools: for the development page and the tests. Nothing here runs any code. */
import { ALL, type Entry, type Run, type Tool, type Tried, type Version } from "../src/features/tools/domain"

const now = () => Math.floor(Date.now() / 1000)
const builtin = (name: string, label: string, about: string, over: Partial<Tool> = {}): Tool => ({ name, label, about, kind: "builtin", available: true, why: null, enabled: true, default: true, aliases: [], leaves: false, ...over })
export const PRICE = `import json


def run(symbol, days=7):
    out = sh(["curl", "-s", f"https://prices.example/{symbol}?days={days}"], timeout=10)
    if out.code:
        raise RuntimeError(out.err)
    return json.loads(out.out)
`
export const BUILTIN: Tool[] = [
  builtin("internal_calculate", "Calculator", "Exact arithmetic, also in other number bases."),
  builtin("internal_datetime", "Date and time", "The time now, time zones, and sums with dates."),
  builtin("internal_regex", "Text patterns", "Finds, counts and checks patterns, letters and words in a text."),
  builtin("internal_context", "Context meter", "How much of the context window is used and left."),
  builtin("internal_python", "Python", "Short programs with numpy, sympy and mpmath, with no network and no files."),
  builtin("notes", "Notes", "Reads, finds and saves the agents' notes.", { available: false, why: "Notes are off on this server." }),
  builtin("skills", "Skills", "Loads the skills that are attached to the alias."),
  builtin("internal_web_search", "Web search", "Searches the web with the address set on the Engine page, at most 5 times in a reply.", { default: false, leaves: true }),
  builtin("internal_web_fetch", "Read web pages", "Reads a public page, a PDF or a YouTube video's transcript, at most 5 times in a reply. Passages that give orders to AI are cut out.", { default: false, leaves: true }),
  builtin("internal_view_image", "Look closer at pictures", "Cuts a picture of the conversation into a grid or an area and shows the enlarged parts to the model.", { default: false }),
  builtin("internal_ask_advisor", "Ask the advisor", "Asks the model that is set as advisor on the Engine page. It sees only what the model wrote to it.", { default: false, leaves: true }),
]
export const own = (over: Partial<Tool> = {}): Tool => ({
  name: "internal_price", label: "Price history", about: "", kind: "system", available: true, why: null, enabled: true, default: false, aliases: [], leaves: false,
  description: "The closing prices of a share. Use it when the user asks what a share cost.", code: PRICE, timeout_s: 15, memory_mib: null, cpus: null, shared: "write", state_mib: 10, rev: 3, updated: now() - 7200, last: { at: now() - 340, ok: true, ms: 412 },
  params: [{ name: "symbol", type: "string", about: "ticker, such as NVDA", required: true, choices: null }, { name: "days", type: "integer", about: "how many days back", required: false, choices: [7, 30, 90] }], ...over,
})
export const OWN: Tool[] = [
  own(),
  own({ name: "internal_slug", label: "Slug", kind: "sandbox", shared: "none", description: "Turns a title into the address part of a page.", timeout_s: null, rev: 1, updated: now() - 86_400 * 3, last: null, params: [{ name: "title", type: "string", about: "", required: true, choices: null }],
    code: 'import re\n\n\ndef run(title):\n    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")\n' }),
]
const RUNS: Run[] = [
  { at: now() - 340, name: "internal_price", alias: "m-trader", args: { symbol: "NVDA", days: 30 }, ok: true, ms: 412, result: '[{"day": "2026-12-23", "close": 188.4}, {"day": "2026-12-22", "close": 186.1}]', error: null },
  { at: now() - 341, name: "internal_calculate", alias: "m-trader", args: { expr: "188.4 / 171.9 - 1" }, ok: true, ms: 1, result: "0.0959860384", error: null },
  { at: now() - 2100, name: "internal_price", alias: "m-trader", args: { symbol: "NVDAA" }, ok: false, ms: 1204, result: null, error: "RuntimeError: curl: (22) The requested URL returned error: 404" },
  { at: now() - 5400, name: "internal_python", alias: "m-base", args: { code: "import math\nprint(math.factorial(40))" }, ok: true, ms: 96, result: "815915283247897734345611269596115894272000000000", error: null },
]
/** What the tools keep: by the tool, and what all of them share. */
const STATE: Record<string, Record<string, unknown>> = {
  internal_price: { "NVDA 30": [{ day: "2026-12-23", close: 188.4 }, { day: "2026-12-22", close: 186.1 }], asked: { NVDA: 41, AMD: 7 }, history: Array.from({ length: 900 }, (_, i) => ({ day: i, close: 100 + (i % 37) })), last_order: 2 ** 60 },
  [ALL]: { exchange_open: true, rates: { USD: 1, EUR: 0.86 } },
}

/** The aliases the fixture knows, with what each changed. */
export const ALIAS_TOOLS: Record<string, Record<string, boolean>> = { "m-base": {}, "m-trader": { internal_price: true, internal_regex: false }, "m-writer": { internal_python: false, internal_ask_advisor: true } }

export interface Answer { status: number; body: unknown }
/** A server of its own state. `try`: what a try answers. */
export function toolsServer(tools: Tool[] = [...OWN, ...BUILTIN], attempt?: (body: Record<string, unknown>) => Tried) {
  let list = tools.map((t) => ({ ...t }))
  const states = new Map(Object.entries(STATE).map(([name, of]) => [name, new Map(Object.entries(of).map(([key, value], i) => [key, { value, at: now() - 340 - i * 4000 }]))]))
  const bytesOf = (key: string, value: unknown) => new TextEncoder().encode(key + JSON.stringify(value)).length
  const held = (name: string) => { const all = [...(states.get(name) ?? [])]; return { keys: all.length, bytes: all.reduce((n, [k, e]) => n + bytesOf(k, e.value), 0) } }
  const aliases = structuredClone(ALIAS_TOOLS), versions = new Map<string, Version[]>()
  const version = (t: Tool, rev: number, over: Partial<Version> = {}): Version => ({ rev, at: t.updated ?? now(), label: t.label, description: t.description, kind: t.kind as Version["kind"], params: t.params, code: t.code, timeout_s: t.timeout_s, memory_mib: t.memory_mib, cpus: t.cpus, shared: t.shared, state_mib: t.state_mib, ...over })
  for (const t of list) if (t.kind !== "builtin") versions.set(t.name, Array.from({ length: t.rev ?? 1 }, (_, i) => version(t, (t.rev ?? 1) - i, i ? { at: (t.updated ?? 0) - i * 5000, timeout_s: 15 - i, code: t.code!.replace("timeout=10", `timeout=${10 - i}`) } : {})))
  const shown = (t: Tool): Tool => ({ ...t, ...(t.kind === "builtin" ? {} : { state: held(t.name) }), aliases: Object.keys(aliases).filter((a) => t.available && t.enabled && (aliases[a][t.name] ?? t.default)) })
  const refuse = (status: number, message: string, more: object = {}): Answer => ({ status, body: { error: { message }, ...more } })
  const keep = (t: Tool, over: Partial<Tool>) => {
    const next = { ...t, ...over, rev: (versions.get(t.name)?.[0].rev ?? 0) + 1, updated: now() }
    versions.set(t.name, [version(next, next.rev), ...(versions.get(t.name) ?? [])])
    list = list.some((x) => x.name === t.name) ? list.map((x) => (x.name === t.name ? next : x)) : [next, ...list]
    return { status: 200, body: { tool: shown(next) } }
  }
  return {
    aliases,
    answer(method: string, address: string, body: Record<string, any> = {}): Answer {
      if (address.startsWith("/v1/tools/env")) return { status: 200, body: { entries: [{ name: "PRICE_KEY", hidden: true, about: "the prices", updated: 1, used_by: [] }, { name: "REGION", hidden: false, about: "", value: "eu", updated: 1, used_by: [] }], limits: { entries: 64, value: 16_384, about: 200, hidden_min: 8 } } }
      const [path, query] = address.split("?"), [name, verb] = path.replace(/^\/v1\/tools\/?/, "").split("/").map(decodeURIComponent), t = list.find((x) => x.name === name)
      if (!name) return { status: 200, body: { available: true, tools: list.map(shown), limits: { tools: 32, timeout_s: 86_400, memory_mib: 1_048_576, cpus: 1024, state_mib: 20 }, shared: held(ALL), system: { ready: true, why: null, user: "basalt-tools" } } }
      if (name === "runs") { const of = new URLSearchParams(query).get("name"); return { status: 200, body: { runs: RUNS.filter((r) => !of || r.name === of) } } }
      if (name === "try") return { status: 200, body: attempt?.(body) ?? { ok: true, result: [{ day: "2026-12-23", close: 188.4 }], stdout: "asked for 7 days\n", error: null, line: null, ms: 388, state: null, shared: null } }
      if (verb === "state") {
        if (name !== ALL && !t) return refuse(404, "no such tool")
        const mine = states.get(name) ?? new Map<string, { value: unknown; at: number }>(), key = new URLSearchParams(query).get("key")
        if (method === "PUT") {
          if (body.clear) mine.clear()
          for (const k of body.remove ?? []) mine.delete(k)
          for (const [k, value] of Object.entries(body.set ?? {})) mine.set(k, { value, at: now() })
          states.set(name, mine)
        }
        if (key && !mine.has(key)) return refuse(404, `${name} keeps nothing under this key`)
        const entries = [...mine].filter(([k]) => !key || k === key).sort(([a], [b]) => (a < b ? -1 : 1)).map(([k, e]): Entry => { const bytes = bytesOf(k, e.value); return { key: k, bytes, at: e.at, ...(bytes > 16_384 && !key ? { cut: true } : { value: e.value }) } })
        return { status: 200, body: { entries, bytes: held(name).bytes, max_bytes: (name === ALL ? 10 : t!.state_mib ?? 10) << 20 } }
      }
      if (verb === "history") return versions.has(name) ? { status: 200, body: { versions: versions.get(name) } } : refuse(404, "no such tool")
      if (verb === "restore") {
        const was = versions.get(name)?.find((v) => v.rev === body.rev)
        if (!was) return refuse(404, "no such version")
        const { rev: _, at: __, deleted: ___, ...content } = was
        return keep(t ?? own({ name, last: null }), content)
      }
      if (method === "DELETE") {
        if (!t) return refuse(404, "no such tool")
        list = list.filter((x) => x !== t)
        versions.set(name, [version(t, (t.rev ?? 0) + 1, { at: now(), deleted: true }), ...(versions.get(name) ?? [])])
        return { status: 200, body: { deleted: true, rev: t.rev } }
      }
      if (t?.kind === "builtin") { Object.assign(t, body); return { status: 200, body: { tool: shown(t) } } }
      if (body.rev !== t?.rev) return refuse(409, "changed in the meantime", { tool: t ? shown(t) : null })
      return keep(t ?? own({ name, last: null }), body)
    },
  }
}
