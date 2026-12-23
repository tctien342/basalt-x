// Which addresses the agent may read: those that the owner wrote, a search found, or a page it read before shows, all in this
// conversation. One that a model puts together itself could carry notes or secrets out of the house, so it is refused.
export interface Said { role: string; content: string; tool_calls?: { id: string; function: { name: string } }[]; tool_call_id?: string }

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

/** Tools whose results hold what strangers wrote: search results, pages, model cards, the rows of a dataset. */
const STRANGERS = new Set(["web_search", "web_fetch", "search_loras", "inspect_lora", "search_datasets", "inspect_dataset", "create_training_set", "read_training_job", "search_skills", "add_skill", "script_read", "script_try"])

/** Whether a stranger's text stands in the conversation: it may try to have something written. */
export function strangers(said: Said[]): boolean {
  const ids = new Set(said.flatMap((m) => m.tool_calls ?? []).filter((c) => STRANGERS.has(c.function.name)).map((c) => c.id))
  return said.some((m) => m.role === "tool" && ids.has(m.tool_call_id ?? ""))
}

/** The addresses that may be read, as they were seen: `same(address)` -> address. */
export function known(said: Said[]): Map<string, string> {
  const out = new Map<string, string>(), tools = new Map<string, string>()
  const add = (u: unknown) => { const key = typeof u === "string" ? same(u) : ""; if (key && !out.has(key)) out.set(key, String(u)) }
  for (const m of said) {
    for (const c of m.tool_calls ?? []) tools.set(c.id, c.function.name)
    if (m.role === "user") written(m.content, true).forEach(add)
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
