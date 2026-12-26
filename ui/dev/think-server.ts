/** Thinking templates and replies led by them, made up from the contract, for the development page and the tests. Nothing here is a measurement. */
import { namesOf, type Picked, type Row, type Template } from "../src/features/thinking/domain"

const now = () => Date.now() / 1000
export const row = (over: Partial<Row> = {}): Row => ({
  name: "fix-bug", title: "Fix a bug", about: "For an error with code: from what is seen to the smallest change.", target_tokens: 700, max_defers: 3, total_cap: 16_000, cap_grace: 1000,
  phases: [{ text: "Symptom:", share: 0.1 }, { text: "Now the likely cause and the evidence for it:", share: 0.45 }, { text: "Now the smallest fix:", share: 0.3 }, { text: "How to verify it:", share: 0.15 }],
  updated: now() - 7200, used_by: ["m-coder"], stats: { replies: 38, inserts: 104, defers: 21, capped: 0, thinking_tokens_median: 742 }, ...over,
})
export const ROWS = (): Row[] => [
  row(),
  row({ name: "agent-step", title: "One step of an agent", about: "For work with tools: where it stands, then the one next action.", target_tokens: 400, phases: [{ text: "Current state:", share: 0.35 }, { text: "Next action and why:", share: 0.65 }], used_by: ["m-agent", "m-reviewer"], stats: { replies: 1204, inserts: 1180, defers: 96, capped: 1, thinking_tokens_median: 318 } }),
  row({ name: "chat", title: "Chat", about: "Everyday questions.", target_tokens: 500, phases: [{ text: "What the user wants:", share: 0.2 }, { text: "Now the key points:", share: 0.8 }], used_by: [], stats: { replies: 0, inserts: 0, defers: 0, capped: 0, thinking_tokens_median: null } }),
]
export interface Answer { status: number; body: unknown }
export function thinkServer(rows = ROWS()) {
  let list = rows
  return {
    get rows() { return list },
    use(alias: string, lead?: unknown) { const names = namesOf(lead); list = list.map((t) => ({ ...t, used_by: [...t.used_by.filter((a) => a !== alias), ...(names.includes(t.name) ? [alias] : [])] })) },
    /** The word "bug" picks fix-bug, "next" agent-step, "?" chat; anything else is not sure enough. */
    pick(message: string, from: string[]): Picked {
      const best = [[/bug|error/i, "fix-bug"], [/next/i, "agent-step"], [/\?/, "chat"]].find(([r, n]) => (r as RegExp).test(message) && from.includes(n as string))?.[1] as string | undefined
      const rest = [...from.filter((n) => n !== best), ...(best ? ["free"] : [])], p = best ? 0.94 : 0.41
      return { from, name: best ?? null, p, probabilities: { ...(best ? { [best]: p } : { free: p }), ...Object.fromEntries(rest.map((n) => [n, Math.round(((1 - p) / rest.length) * 100) / 100])) }, ms: 480, model: "base", why: best ? null : "unsure", sure: 0.6 }
    },
    answer(method: string, path: string, body: Partial<Template> & { message?: string; templates?: string[]; alias?: string } = {}): Answer {
      if (path.endsWith("/v1/thinking/pick")) return { status: 200, body: this.pick(body.message ?? "", body.templates ?? list.filter((t) => t.used_by.includes(body.alias ?? "")).map((t) => t.name)) }
      const name = decodeURIComponent(path.replace(/^\/v1\/thinking\/templates\/?/, "")), t = list.find((x) => x.name === name)
      if (!name) return { status: 200, body: { templates: list, broken: [], supported: true, handover: "Considering the limited time by the user, I have to give the solution based on the thinking directly now." } }
      if (method === "DELETE") {
        if (!t) return { status: 404, body: { error: { message: "no such template" } } }
        if (t.used_by.length) return { status: 409, body: { error: { message: "an alias uses it" }, used_by: t.used_by } }
        list = list.filter((x) => x !== t)
        return { status: 200, body: { deleted: true } }
      }
      const bad = body.phases?.findIndex((p) => /wrong/.test(p.text)) ?? -1
      if (bad >= 0) return { status: 400, body: { error: { message: "the server does not take this heading", field: `phases.${bad}.text` } } }
      const next = { ...row({ used_by: [], stats: undefined }), ...t, ...body, name, updated: now() } as Row
      list = t ? list.map((x) => (x === t ? next : x)) : [...list, next]
      const { used_by: _, stats: __, updated: ___, ...template } = next
      return { status: 200, body: template }
    },
  }
}

const THOUGHTS = [
  "The function should return the last n lines, but for a large file it sometimes returns one line too few. Small files are fine, so the reading in blocks matters.",
  "The loop goes backwards from the end in steps of 4096 bytes and stops as soon as data holds n newlines. For a small file the loop ends because end reaches 0, and then everything was read.",
  "Let me count newlines against lines. A file that ends with a newline has one newline for each line. To have n whole lines I need the newline before the first of them as well, that is n + 1 newlines.",
  "Wait, what if the file does not end with a newline? Then the last line has none, and n newlines are just enough: the first of them ends the line before.",
  "So with a trailing newline, n newlines give n - 1 whole lines and the end of one more. splitlines()[-n:] then takes a line that is cut at its start. Is that one line too few, or a broken line?",
  "Say n = 2 and the block starts inside a line: \"ond\\nthird\\nfourth\\n\" has 3 newlines, so that one is fine. With \"ird\\nfourth\\n\" there are 2, the loop stops, and the result is [\"ird\", \"fourth\"]: the first is cut.",
  "And if the block border falls right on a newline, data begins with \"\\n\" and splitlines gives an empty first line. Then a whole line is missing, which is what was reported.",
  "Actually the seek is worth a look too:\n\n```python\nend -= step\nf.seek(end)\ndata = f.read(step) + data\n```\n\nThat reads the right bytes in the right order, so nothing is lost there.",
  "The smallest change is the condition: `data.count(b\"\\n\") <= n` instead of `< n`. The loop then goes on until there are n + 1 newlines, or the start of the file.",
  "Things to check:\n- a file without a newline at its end\n- n larger than the number of lines\n- an empty file",
  "Without a newline at the end, n + 1 newlines are one more than needed. That only reads a little more; [-n:] still takes the last n. An empty file gives an empty list as before.",
  "Could a count over the whole of data be slow for a huge n? It counts again in every step, which is quadratic in blocks, but that was so before and is not what was asked.",
  "To verify: write 10,000 lines of different lengths, and compare tail(path, n) with the plain readlines()[-n:] for n from 1 to 300. Before the change it differs at some n, after it at none.",
  "One more test puts the border on a newline: a last line of 4095 characters and its newline fill a block exactly. With n = 1 the old code returns the line, with n = 2 it lacks the one before.",
  "Hmm, should decode() be a concern when a block border cuts a character of several bytes? The bytes are joined before they are decoded, so no.",
  "I am sure of the cause and the change. The answer should have the one line, why, and the test.",
]
const ANSWER = "The loop stops one newline too early. A file that ends with a newline needs **n + 1** of them to hold *n* whole lines, so the first line is cut or missing when it crosses a block border.\n\n```python\nwhile end > 0 and data.count(b\"\\n\") <= n:\n```\n\nTo check it, compare `tail(path, n)` with `readlines()[-n:]` on a file of 10,000 lines of different lengths, for n from 1 to 300."
const size = (s: string) => Math.round(s.length / 4.2)

/** The pieces of a streamed reply, with the marks of the contract. `wide`: how much longer than the text itself the thinking of this one is. */
export function reply(template: Template | null, wide = 1): object[] {
  const out: object[] = [], delta = (d: object, more: object = {}) => out.push({ choices: [{ delta: d }], ...more }), text = (s: string) => { for (const bit of s.match(/[\s\S]{1,9}/g) ?? []) delta({ reasoning_content: bit }) }
  const thoughts = Array.from({ length: Math.round(THOUGHTS.length * (template ? 1 : 1.5) * wide) }, (_, i) => THOUGHTS[i % THOUGHTS.length]), phases = template?.phases ?? [], tokens = phases.map(() => 0)
  let i = 0, used = 0, total = 0, defers = 0, inserts = 0, off = 0
  if (template) delta({}, { thinking_steer: { kind: "start", phase: 0, text: "", at: 0, used: 0 } })
  for (const t of thoughts) {
    text(`${t}\n\n`); used += size(t); total += size(t)
    if (!template) continue
    tokens[i] = used
    const over = used >= template.target_tokens * phases[i].share, last = t.split("\n").at(-1)!, sentence = last.split(/(?<=[.!?])\s+/).at(-1)!
    if (!over) continue
    if (i + 1 >= phases.length) break
    const why = sentence.endsWith("?") ? "question" : /\b(wait|but|hmm|actually|however)\b/i.test(sentence) ? "hedge" : /^\s*[-*]\s/.test(last) ? "list" : ""
    if (why && defers < (template.max_defers ?? 3)) { defers++; off++; delta({}, { thinking_steer: { kind: "defer", phase: i, text: "", at: total, used, why } }); continue }
    i++; inserts++
    delta({ reasoning_content: `${phases[i].text}\n` }, { thinking_steer: { kind: "insert", phase: i, text: `${phases[i].text}\n`, at: total, used } })
    used = defers = 0
  }
  if (template) delta({}, { thinking_steer: { kind: "done", phase: i, text: "", at: total, used } })
  for (const bit of ANSWER.match(/[\s\S]{1,9}/g) ?? []) delta({ content: bit })
  const answer = size(ANSWER)
  out.push({ choices: [{ delta: {}, finish_reason: "stop" }], ...(template ? { thinking_template: { name: template.name, phases: phases.map((p, n) => ({ text: p.text, budget: Math.round(template.target_tokens * p.share), tokens: tokens[n] })), inserts, defers: off, self: 0, capped: false, thinking_tokens: total, answer_tokens: answer } } : {}) })
  out.push({ choices: [], usage: { prompt_tokens: 240, completion_tokens: total + answer, completion_tokens_details: { reasoning_tokens: total } } })
  return out
}
