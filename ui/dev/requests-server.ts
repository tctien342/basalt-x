/** `GET /api/monitor` made up, for the development page and the tests: so many requests and sessions of several clients, all of it invented. */
import type { MonitorRequestRecord, Session, SessionTurn, Who } from "../src/api/types"

export const WHO: Record<string, Who> = {
  "claude-code": { id: "claude-code", name: "Claude Code", kind: "harness", version: "2.1.358" }, codex: { id: "codex", name: "Codex", kind: "harness" }, opencode: { id: "opencode", name: "OpenCode", kind: "harness" },
  "open-webui": { id: "open-webui", name: "Open WebUI", kind: "web" }, console: { id: "console", name: "Basalt-X", kind: "console" }, own: { id: "own", name: "The engine", kind: "own" },
  python: { id: "python", name: "Python", kind: "sdk", version: "3.11" }, "claude-agent-sdk": { id: "claude-agent-sdk", name: "Claude Agent SDK", kind: "harness" }, crush: { id: "crush", name: "Crush", kind: "harness" },
  openai: { id: "openai", name: "OpenAI SDK", kind: "sdk" }, curl: { id: "curl", name: "curl", kind: "sdk" }, unknown: { id: "unknown", name: "Unknown client", kind: "unknown" },
}
const MORE = ["Goose", "Cline", "Kilo", "Pi", "OMP", "Qwen", "Copilot", "Kimi", "Grok", "Roo", "LibreChat"].map((name): Who => ({ id: name.toLowerCase(), name, kind: "harness" })), HANDS = ["Kitchen display", "Weather bot"].map((name): Who => ({ id: `name:${name}`, name, kind: "named" }))
const other = (w: Who): Who => (w.kind === "sdk" || w.kind === "unknown" ? { ...w, other: true } : w)
const IDS = ["claude-code", "claude-code", "opencode", "codex", "console", "open-webui", "claude-code", "openai", "own", "curl", "unknown", "python", "claude-agent-sdk", "crush"], MODELS = ["code-lead", "m-base", "story-teller"]
const ASKS = ["Why does the queue stop when two workers finish at once?", "Draw the parts of a tide clock", "Rename the settings of the lamp", "Write a test for the calendar", "What did the last run change?", "Make the list of bakeries shorter"]
const at = <T,>(list: readonly T[], i: number): T => list[i % list.length]

const PY = 'import json\n\n\ndef tide(hours: float, height: float = 2.4) -> dict:\n    """The height of the water so many hours after high water."""\n    from math import cos, pi\n    return {"hours": hours, "height": round(height * cos(pi * hours / 6.2), 2)}\n'
const FILE = `${PY}${Array.from({ length: 60 }, (_, i) => `\n\ndef lamp_${i}(on: bool):\n    # lamp ${i} of the pier\n    return "bright" if on and ${i} % 2 else "dark"`).join("")}\n`
const DIFF = "diff --git a/tide.py b/tide.py\n--- a/tide.py\n+++ b/tide.py\n@@ -4,3 +4,4 @@ def tide(hours, height):\n     from math import cos, pi\n-    return height * cos(pi * hours / 6)\n+    period = 6.2\n+    return round(height * cos(pi * hours / period), 2)\n"
const ANSWER = (n: number) => `## Step ${n}: the clock keeps time\n\nThe period was **6 hours** and has to be 6.2. What changed:\n\n- \`tide.py\` uses the measured period\n- the test looks at *three* tides, not at one\n\n\`\`\`python\n${PY}\`\`\`\n\n| Hour | Height |\n|---|---|\n| 0 | 2.40 m |\n| 3 | 0.12 m |\n\n${"The water stands still for some minutes at its highest, so a reading there says little about the period. ".repeat(4)}`
const THINKS = "The period is too short, so the clock runs ahead by some minutes each day. I look at the file first, then at the test. ".repeat(6)

interface Call { name: string; args: object; result: string }
const CALLS: Call[] = [
  { name: "Read", args: { file_path: "/work/tide/tide.py" }, result: FILE.split("\n").map((l, i) => `${String(i + 1).padStart(6)}\t${l}`).join("\n") },
  { name: "Bash", args: { command: "cd /work/tide && python -m pytest -q tests | tail -5", description: "Run the tests" }, result: "..F....\nFAILED tests/test_tide.py::test_period - assert 0.0 == 0.12\n1 failed, 6 passed in 0.41s" },
  { name: "Edit", args: { file_path: "/work/tide/tide.py", old_string: "    return height * cos(pi * hours / 6)", new_string: "    period = 6.2\n    return round(height * cos(pi * hours / period), 2)" }, result: "The file /work/tide/tide.py has been updated." },
  { name: "Bash", args: { command: "git diff" }, result: DIFF },
  { name: "WebFetch", args: { url: "https://tides.example/pier.json" }, result: JSON.stringify({ pier: "north", tides: Array.from({ length: 24 }, (_, i) => ({ hour: i, height: Math.round(240 * Math.cos((Math.PI * i) / 6.2)) / 100 })) }) },
  { name: "Grep", args: { pattern: "period", path: "/work/tide" }, result: "tide.py:7:    period = 6.2\ntests/test_tide.py:12:def test_period():" },
]

/** One long session: a request asks for a tool, or answers and is asked again. Four steps a request, more or less. */
function turnsOf(steps: number, now: number): SessionTurn[] {
  const n = Math.max(1, Math.round(steps / 4)), out: SessionTurn[] = []
  for (let i = 0; i < n; i++) {
    const asks = i % 8 === 0, ends = i % 8 === 7 || i === n - 1, before = CALLS[(i - 1 + CALLS.length) % CALLS.length], call = CALLS[i % CALLS.length], began = now - (n - i) * 40
    out.push({
      id: `t${i}`, model: "code-lead", path: "/v1/messages", kind: "chat", state: "completed", started_at: began, finished_at: began + 32, wallclock_s: 32, first_token_s: 2, wrote_s: 9, before: i * 2,
      who: WHO["claude-code"], usage: { prompt_tokens: 20_000 + i * 700, completion_tokens: 640 }, timings: { prompt_ms: 1800, cached: 19_000 + i * 700 } as never,
      fresh: asks ? [{ role: "user", text: `<system-reminder>\nToday is a made-up day.\n</system-reminder>\n${at(ASKS, i / 8)}\n\nLook at \`tide.py\` and at this drawing: [image/png, 120 KB]` }] : [{ role: "tool", text: before.result, id: `c${i - 1}` }],
      reasoning: THINKS, steps: [], output: ends ? ANSWER(i) : i % 3 ? "" : "I look at the next file.", tool_calls: ends ? [] : [{ id: `c${i}`, name: call.name, arguments: JSON.stringify(call.args) }],
    } as SessionTurn)
  }
  return out
}

export interface Made { requests?: number; steps?: number; /** The newest one of each list still runs, and grows. */ running?: boolean; clients?: number }
export function requestsServer({ requests = 5000, steps = 1000, running = false, clients = 0 }: Made = {}) {
  // `clients`: so many different ones, the libraries after all that are known
  const all = [...Object.values(WHO).filter((w) => !other(w).other), ...HANDS, ...MORE], some = clients ? [...all.slice(0, clients > 3 ? clients - 1 : clients), ...(clients > 3 ? Object.values(WHO).filter((w) => other(w).other) : [])] : IDS.map((id) => WHO[id])
  const now = Date.now() / 1000, turns = turnsOf(steps, now)
  const rows = Array.from({ length: requests }, (_, i) => {
    const who = at(some, i * 7 + (i >> 3)), own = who.id === "own", failed = i % 37 === 5, began = now - 30 - i * 97, long = 2 + (i * 13) % 50
    return { id: `r${i}`, path: "/v1/chat/completions", model: at(MODELS, i >> 1), kind: own ? "background" : "chat", background: own, task: own ? "Notes" : "", state: failed ? "error" : "completed", http_status: failed ? 503 : 200, error: failed ? { message: "the made-up queue was full" } : null,
      asked: own ? "" : `${at(ASKS, i)}${i % 5 ? "" : " Say it in two short sentences, please, and name the file."}`, started_at: began, finished_at: began + long, wallclock_s: long, first_token_s: 1.2, wrote_s: long / 2, stream: true, session: own ? "" : `s${i % 400}`, who,
      usage: { prompt_tokens: 12_000 + (i * 31) % 90_000, completion_tokens: 200 + (i * 17) % 900 }, timings: { prompt_ms: 900, decode_ms: 1000 * (long - 2), cached: 11_000 } } as unknown as MonitorRequestRecord & Row
  })
  interface Row { id: string; model: string; kind: string; state: string; started_at: number; asked: string; who: Who; finished_at: number | null }
  const sessions = Array.from({ length: Math.min(400, Math.max(1, requests)) }, (_, i) => ({ id: `s${i}`, title: i ? `${at(ASKS, i)} (${i})` : "Repair the tide clock of the pier", models: i % 9 ? [at(MODELS, i)] : [at(MODELS, i), "m-base"], first: now - 9000 - i * 900, last: now - 20 - i * 900, requests: i ? 3 + (i % 30) : turns.length,
    failed: i % 11 === 4 ? 1 : 0, busy_s: 300, out: 9000, own: 0, client: i ? i % 20 : steps / 4, running: 0, who: at(some.filter((x) => x.id !== "own"), i * 7) }) as Session & { who: Who })
  if (running) { const last = turns.at(-1)!; Object.assign(last, { state: "generating", finished_at: null, wallclock_s: null, output: "" }); Object.assign(rows[0], { state: "generating", finished_at: null, wallclock_s: null, asked: ASKS[0], started_at: now - 3 }); sessions[0].running = 1 }
  const grown = () => (running ? ANSWER(1).repeat(40).slice(0, Math.floor((Date.now() / 1000 - now) * 160)) : "")
  const detail = (r: (typeof rows)[number]) => ({ ...r, session: "s0", reasoning: THINKS, output: r.finished_at === null ? grown() : ANSWER(1), steps: [], tools: [], tool_calls: [], response: "",
    input: JSON.stringify({ model: r.model, system: "You are Claude Code, made up for a test.\n\n# Rules\n\n- Say what you did.", messages: turns.slice(-60).flatMap((t) => [...t.fresh.map((f) => ({ role: f.role === "tool" ? "user" : f.role, content: f.role === "tool" ? [{ type: "tool_result", tool_use_id: f.id, content: f.text }] : f.text })), { role: "assistant", content: [...(t.output ? [{ type: "text", text: t.output }] : []), ...(t.tool_calls ?? []).map((c) => ({ type: "tool_use", id: c.id, name: c.name, input: JSON.parse(c.arguments ?? "{}") }))] }]) }, null, 2) })
  const count = <T,>(list: T[], key: (x: T) => object) => { const all = new Map<string, { count: number }>(); for (const x of list) { const k = key(x), id = JSON.stringify(k), had = all.get(id); if (had) had.count++; else all.set(id, { ...k, count: 1 }) } return [...all.values()] }

  // two programs that say only their library, one on this machine: naming one names all that comes from there
  const hands = new Map<string, Who>(), from = (r: { who: Who }, i: number) => (r.who.kind === "sdk" || r.who.id === "unknown" ? { from: { key: String(i % 2).repeat(24), place: i % 2 ? "this machine" : "an address that ends in .57" } } : {})
  const called = <T extends { who: Who }>(list: T[]) => { const was = list.map((r, i) => ({ who: r.who, ...from(r, i) })); return () => list.forEach((r, i) => Object.assign(r, was[i], was[i].from && hands.has(was[i].from.key) ? { who: hands.get(was[i].from.key) } : {})) }
  const again = [called(rows), called(sessions)], whos = () => [...Object.values(WHO), ...MORE, ...HANDS, ...hands.values()].map(other), known = Object.values(WHO).filter((w) => w.kind === "harness" || w.kind === "web")
  again.forEach((f) => f())

  return function answer(path: string, body?: { key: string; client: string | null }): { status: number; body: unknown } | null {
    const url = new URL(path, "http://made.up"), q = (k: string) => url.searchParams.get(k) ?? "", has = (text: string) => text.toLowerCase().includes(q("find").toLowerCase())
    if (url.pathname === "/api/monitor/clients") {
      if (!body) return { status: 200, body: { clients: known } }
      if (body.client) hands.set(body.key, { ...(known.find((w) => w.id === body.client) ?? { id: body.client, name: body.client.slice(5), kind: "named" }), how: "hand" }); else hands.delete(body.key)
      again.forEach((f) => f())
      return { status: 200, body: { client: body.client } }
    }
    if (url.pathname !== "/api/monitor") return null
    const ok = (answer: unknown) => ({ status: 200, body: answer }), before = Number(q("before")) || Infinity
    if (url.searchParams.has("sessions")) {
      const limit = Number(q("limit")) || 60, fit = sessions.filter((s) => has([s.title, ...s.models, s.id].join(" ")) && (!q("who") || s.who.id === q("who") || (q("who") === "other" && !!other(s.who).other)) && (!q("model") || s.models.includes(q("model"))) && (!q("state") || (q("state") === "running" ? s.running > 0 : s.failed > 0)) && s.last < before)
      return ok({ sessions: fit.slice(0, limit), kept: true, days: 7, more: fit.length > limit, whos: whos(), groups: count(sessions, (s) => ({ who: s.who.id, models: s.models, state: s.running ? "running" : s.failed ? "failed" : "" })) })
    }
    if (q("session")) {
      const s = sessions.find((x) => x.id === q("session"))
      if (!s) return { status: 404, body: { error: { message: "session not found" } } }
      const last = turns.at(-1)!, all = s.id === "s0" ? [...turns.slice(0, -1), running ? { ...last, output: grown() } : last] : turnsOf(12, s.last).map((t) => ({ ...t, id: `${s.id}${t.id}` }))
      const fit = all.filter((t) => t.started_at > (Number(q("after")) || 0) && t.started_at < before)
      return ok({ session: s, turns: fit.slice(-40), more: fit.length > 40 })
    }
    if (q("id")) {
      const r = rows.find((x) => x.id === q("id")), whole = r && detail(r)
      if (!whole) return { status: 404, body: { error: { message: "request not found" } } }
      if (!q("output")) return ok(whole)
      const { input: _, tools: __, ...rest } = whole
      return ok({ ...rest, output: whole.output.slice(Number(q("output"))), reasoning: whole.reasoning.slice(Number(q("reasoning"))), steps: [] })
    }
    const limit = Math.min(1000, Number(q("limit")) || 100)
    const fit = rows.filter((r) => (!q("kind") || r.kind === q("kind")) && (!q("model") || r.model === q("model")) && (!q("who") || r.who.id === q("who") || (q("who") === "other" && !!other(r.who).other)) && (!q("state") || (q("state") === "running" ? r.finished_at === null : r.state === q("state"))) && has([r.asked, r.model, r.id].join(" ")) && r.started_at < before)
    return ok({ requests: fit.slice(0, limit), in_flight: 0, days: 7, more: fit.length > limit, whos: whos(), groups: count(rows, (r) => ({ kind: r.kind, model: r.model, state: r.state, who: r.who.id })) })
  }
}
