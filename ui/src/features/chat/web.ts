// Which addresses the agent reads without asking. Any public one, until a stranger's text stands in the conversation: such a text could
// talk the model into an address that carries notes or secrets out of the house. From then on: those that the owner wrote, a search found
// or a page shows, the owner's sites, and the front page of a site; for any other one the owner is asked.
import type { Attachment } from "./attach"

export interface Said { role: string; content: string; meta?: { screened?: string; steps?: { user?: string[] }[]; /** The agent's skills whose text went with it (skills.ts). */ skills?: string[] }; tool_calls?: { id: string; function: { name: string } }[]; tool_call_id?: string; files?: Attachment[] }

export const NOT_READ = "This page was not read: do not name it as a page you read. If you use a search's excerpt of it, say that it is the excerpt."

/** Large public sites of others: what is asked of them reaches nobody who could have written the text. */
const OPEN = new Set(["github.com", "raw.githubusercontent.com", "registry.npmjs.org", "www.npmjs.com", "pypi.org", "crates.io", "huggingface.co", "arxiv.org", "stackoverflow.com", "developer.mozilla.org", "en.wikipedia.org", "vi.wikipedia.org"])

/** How many searches and pages one answer may have. */
export const WEB_CALLS = 10

/** What two spellings of one address share: no scheme, name or fragment, no slash at the end. "" for none. */
export function same(raw: string): string {
  try {
    const u = new URL(/^https?:\/\//i.test(raw) ? raw : `https://${raw}`)
    return `${u.host}${u.pathname.replace(/\/+$/, "")}${u.search}`
  } catch {
    return ""
  }
}

const FULL = /https?:\/\/[^\s<>"'`\\]+/gi
/** An owner writes "nextjs.org/docs" too. */
const LOOSE = /(?:https?:\/\/|\b(?:[a-z0-9-]+\.)+[a-z]{2,}\b)[^\s<>"'`\\]*/gi

/** The addresses in a text, without the punctuation of the sentence or the Markdown around them. */
export function written(text: string, loose = false): string[] {
  return (text.match(loose ? LOOSE : FULL) ?? []).map((u) => {
    let out = u.split("](")[0]
    for (let was = ""; was !== out;) {
      was = out
      out = out.replace(/[.,;:!?*_\]}|]+$/, "")
      if (out.endsWith(")") && out.split(")").length > out.split("(").length) out = out.slice(0, -1)
    }
    return out
  })
}

/** Tools whose results hold what strangers wrote: search results, pages, model cards, the rows of a dataset, the passages of a documentation site, the answers of a comparison. */
export const STRANGERS: ReadonlySet<string> = new Set(["web_search", "web_fetch", "find_library", "ask_advisor", "search_loras", "inspect_lora", "search_datasets", "inspect_dataset", "create_training_set", "read_training_job", "search_skills", "add_skill", "search_knowledge", "script_read", "script_try", "tool_read", "tool_try", "skill_read", "skill_try", "read_comparison"])

/** The server's or the page's own refusal (tools.ts, NOT_READ): nothing of the site is in it. */
const unread = (content: string) => { try { const got = JSON.parse(content); return typeof got?.error === "string" && got.note === NOT_READ } catch { return false } }

/** What the user wrote in a message: a question, or what they said while the assistant worked (steer.ts), which stands in its reply. */
export const heard = (m: Said): string[] => (m.role === "user" ? [m.content] : m.role === "assistant" ? (m.meta?.steps ?? []).flatMap((s) => s?.user ?? []) : [])

/** Whether a stranger's text stands in the conversation: it may try to have something written. `trust`: what the engine found clean, or kept from the model, does not count (screen.ts; only in Auto).
 * A call that only got the text of its skill (`meta.skills`) did not run: that text is ours. */
export function strangers(said: Said[], trust = false): boolean {
  const ids = new Set(said.flatMap((m) => m.tool_calls ?? []).filter((c) => STRANGERS.has(c.function.name)).map((c) => c.id))
  return said.some((m) => m.role === "tool" && ids.has(m.tool_call_id ?? "") && !m.meta?.skills && !unread(m.content) && !(trust && (m.meta?.screened === "clean" || m.meta?.screened === "held")))
}

/** The address to ask for: as it was seen in the conversation, else the model's own without a name, password or fragment. `ask`: not without the owner's yes. Null: no web address. */
export function reading(raw: string, said: Said[]): { url: string; ask: boolean } | null {
  const seen = known(said).get(same(raw))
  if (seen) return { url: seen.replace(/^(http:\/\/|(?!https:\/\/))/i, "https://"), ask: false }
  if (!same(raw)) return null
  const u = new URL(/^https?:\/\//i.test(raw) ? raw : `https://${raw}`)
  // a name of two labels has to be registered before anything can be sent to it, so a front page carries nothing out
  const front = u.pathname === "/" && !u.search && /^(www\.)?[^.]+\.[^.]+$/.test(u.host)
  const owners = said.some((m) => heard(m).some((t) => written(t, true).some((w) => same(w).split(/[/?]/)[0] === u.host)))
  return { url: `https://${u.host}${u.pathname}${u.search}`, ask: !front && !owners && !OPEN.has(u.host) && strangers(said) }
}

/** An address with room for something carried out: the owner sees it whatever the engine says. */
export function roomy(address: string): boolean {
  const u = new URL(address), rest = `${u.pathname}${u.search}`
  return u.search.length > 80 || rest.length > 200 || u.host.length > 60 || (rest.match(/%[0-9a-f]{2}/gi) ?? []).length > 8 || /[a-z0-9+_=]{33,}/i.test(rest)
}

/** The addresses of the conversation, as they were seen: `same(address)` -> address. */
export function known(said: Said[]): Map<string, string> {
  const out = new Map<string, string>(), tools = new Map<string, string>()
  const add = (u: unknown) => { const key = typeof u === "string" ? same(u) : ""; if (key && !out.has(key)) out.set(key, String(u)) }
  for (const m of said) {
    for (const c of m.tool_calls ?? []) tools.set(c.id, c.function.name)
    for (const t of heard(m)) written(t, true).forEach(add)
    const tool = m.role === "tool" ? tools.get(m.tool_call_id ?? "") : undefined
    if (tool !== "web_search" && tool !== "web_fetch") continue
    let got: { url?: unknown; text?: unknown; links?: unknown; results?: unknown }
    try { got = JSON.parse(m.content) ?? {} } catch { continue }
    if (tool === "web_search") { if (Array.isArray(got.results)) got.results.forEach((r) => add(r?.url)) }
    else {
      add(got.url)
      if (Array.isArray(got.links)) got.links.forEach(add)
      if (typeof got.text === "string") written(got.text).forEach(add)
    }
  }
  return out
}
