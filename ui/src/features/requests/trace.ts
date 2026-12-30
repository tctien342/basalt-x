/** What the model did in a request and in a whole conversation, step by step, from the monitor's records. No React. */
import type { MonitorToolCall, PrivateStep, Session, SessionTurn } from "@/api/types"
import { waitingOf } from "@/lib/waiting"
import { isNum } from "@/lib/format"
import { counts, isLive, type Rec } from "./model"

export type Piece = { kind: "thinking"; text: string; /** Seconds it took, where that is known. */ seconds: number | null } | { kind: "own"; step: PrivateStep; /** What the client got of it, as text. */ record: string }

/** The thinking and between it the private calls, each where it was made. A call that runs, or whose text was cut off, stands at the end. */
export function pieces(d: Partial<Pick<Rec, "reasoning" | "steps" | "first_token_s" | "wrote_s" | "wallclock_s">>): Piece[] {
  const text = d.reasoning ?? "", steps = d.steps ?? [], out: Piece[] = []
  let at = 0, since = d.first_token_s ?? null
  const think = (to: number, until: number | null) => {
    const part = waitingOf(text.slice(at, to)).rest.trim()
    if (part) out.push({ kind: "thinking", text: part, seconds: isNum(since) && isNum(until) && until > since ? until - since : null })
  }
  for (const step of steps) {
    if (step.from !== null && step.to !== null) { think(step.from, step.at_s); at = step.to }
    else if (step === steps.at(-1)) { think(text.length, step.at_s); at = text.length }
    out.push({ kind: "own", step, record: step.from !== null && step.to !== null ? text.slice(step.from, step.to) : "" })
    since = step.at_s + (step.ms ?? 0) / 1000
  }
  think(text.length, d.wrote_s ?? d.wallclock_s ?? null)
  return out
}

/** A tool's name as it is shown, and in a few words what it was asked. */
export const toolName = (name: string) => name.replace(/^internal_/, "")
const SAYS = ["command", "cmd", "path", "file_path", "expr", "code", "query", "queries", "question", "pattern", "url", "name", "operation", "description", "prompt"]
export function argsOf(raw: string): Record<string, unknown> | null {
  try { const v: unknown = JSON.parse(raw); return v && typeof v === "object" && !Array.isArray(v) ? (v as Record<string, unknown>) : null } catch { return null }
}
export function gist(raw: string): string {
  const args = argsOf(raw), inner = args && args.args && typeof args.args === "object" ? (args.args as Record<string, unknown>) : args
  if (!inner) return raw.replace(/\s+/g, " ").slice(0, 200)
  const v = SAYS.map((k) => inner[k]).find((x) => (typeof x === "string" && x.trim()) || (Array.isArray(x) && x.length)) ?? Object.values(inner).find((x) => typeof x === "string")
  return (Array.isArray(v) ? v.join(", ") : typeof v === "string" ? v : "").trim().replace(/\s+/g, " ").slice(0, 200)
}

/** What people wrote, apart from the blocks a harness puts around it. */
export function spoken(text: string): { said: string; added: string } {
  const added: string[] = [], said = text.replace(/<([A-Za-z]+(?:[-_][A-Za-z]+)+)(?![A-Za-z_-])[^>]*>[\s\S]*?<\/\1>/g, (x) => { added.push(x); return "" }).trim()
  return said ? { said, added: added.join("\n\n") } : { said: text.trim(), added: "" }
}

export type Step =
  | { kind: "user"; id: string; text: string; cut: number; at: number }
  | { kind: "read"; id: string; turn: SessionTurn }
  | { kind: "thinking"; id: string; text: string; seconds: number | null; live: boolean }
  | { kind: "own"; id: string; step: PrivateStep; record: string; live: boolean; /** When it began. */ began: number }
  | { kind: "answer"; id: string; text: string; live: boolean }
  | { kind: "client"; id: string; call: MonitorToolCall; result: { text: string; cut: number } | null; /** Until the client asked again. */ seconds: number | null; waits: boolean }
  | { kind: "result"; id: string; text: string; cut: number }
  | { kind: "error"; id: string; text: string }

/** The whole conversation as one list. The results that a client sends with a request go to the calls of the one before. */
export function stepsOf(turns: readonly SessionTurn[], last = true): Step[] {
  const out: Step[] = []
  let open: Extract<Step, { kind: "client" }>[] = [], ended: number | null = null
  turns.forEach((t, n) => {
    const live = isLive(t), id = t.id
    for (const [i, f] of (t.fresh ?? []).entries()) {
      if (f.role !== "tool") { if (f.text.trim()) out.push({ kind: "user", id: `${id}u${i}`, text: f.text, cut: f.cut ?? 0, at: t.started_at }); continue }
      const call = open.find((c) => !c.result && f.id && c.call.id === f.id) ?? open.find((c) => !c.result)
      if (!call) { out.push({ kind: "result", id: `${id}r${i}`, text: f.text, cut: f.cut ?? 0 }); continue }
      call.result = { text: f.text, cut: f.cut ?? 0 }; call.waits = false; call.seconds = ended === null ? null : Math.max(0, t.started_at - ended)
    }
    for (const c of open) c.waits = false
    open = []
    out.push({ kind: "read", id: `${id}p`, turn: t })
    const said = !!t.output || !!t.tool_calls?.length, list = pieces(t)
    list.forEach((p, i) => {
      const now = live && !said && i === list.length - 1
      out.push(p.kind === "own" ? { kind: "own", id: `${id}s${i}`, step: p.step, record: p.record, live: now && p.step.ms === null, began: t.started_at + p.step.at_s } : { kind: "thinking", id: `${id}s${i}`, text: p.text, seconds: p.seconds, live: now })
    })
    if (t.output?.trim()) out.push({ kind: "answer", id: `${id}a`, text: t.output, live: live && !t.tool_calls?.length })
    for (const [i, call] of (t.tool_calls ?? []).entries()) {
      const step: Extract<Step, { kind: "client" }> = { kind: "client", id: `${id}c${i}`, call, result: null, seconds: null, waits: !live && last && n === turns.length - 1 }
      out.push(step); open.push(step)
    }
    if (t.state === "error") out.push({ kind: "error", id: `${id}e`, text: t.error?.message ?? "The request failed" })
    ended = t.finished_at ?? null
  })
  return out
}

/** A square of the strip over the steps. `ids`: the steps it stands for, the one it goes to first. `read`: the prompt was read right before. */
export interface Mark { key: string; ids: string[]; lane: 0 | 1 | 2; look: "user" | "read" | "thinking" | "answer" | "own" | "client" | "failed"; read: boolean; live: boolean; label: string }
export function marksOf(steps: readonly Step[]): Mark[] {
  const out: Mark[] = [], short = (s: string) => { const line = s.trim().replace(/\s+/g, " "); return line.length > 90 ? `${line.slice(0, 90)}…` : line }
  let read: string | null = null
  const add = (s: Step, lane: Mark["lane"], look: Mark["look"], label: string, n = 0) => {
    const takes = read !== null && lane === 1
    if (read !== null && !takes) out.push({ key: read, ids: [read], lane: 1, look: "read", read: false, live: false, label: "Prompt read" })
    out.push({ key: `${s.id}${n || ""}`, ids: takes ? [s.id, read!] : [s.id], lane, look, read: takes, live: "live" in s && s.live, label })
    read = null
  }
  for (const s of steps) {
    if (s.kind === "read") { read = s.id; continue }
    if (s.kind === "user") add(s, 0, "user", `User: ${short(spoken(s.text).said)}`)
    else if (s.kind === "thinking") add(s, 1, "thinking", `Thinking: ${short(s.text.slice(0, 300))}`)
    else if (s.kind === "answer") add(s, 1, "answer", `Answer: ${short(s.text.slice(0, 300))}`)
    else if (s.kind === "error") add(s, 1, "failed", `Failed: ${short(s.text)}`)
    else if (s.kind === "own") s.step.calls.forEach((c, n) => add(s, 2, c.ok === false ? "failed" : "own", `On the engine: ${toolName(c.tool)} ${short(gist(c.args))}${c.ok === false ? ", failed" : ""}`, n))
    else if (s.kind === "client") add(s, 2, "client", `On the client: ${s.call.name || "tool"} ${short(gist(s.call.arguments ?? ""))}`)
    else add(s, 2, "client", "Result from the client")
  }
  if (read !== null) out.push({ key: read, ids: [read], lane: 1, look: "read", read: false, live: true, label: "Reading the prompt" })
  return out
}

export type View = "all" | "tools" | "talk"
/** The steps of a view; the reading of a prompt belongs to "all". */
export const inView = (s: Step, view: View): boolean => view === "all" || s.kind === "user" || s.kind === "error" || (view === "tools" ? s.kind === "own" || s.kind === "client" || s.kind === "result" : s.kind === "answer")

/** Seconds of a conversation by who worked. The time in which a person thought about the next question is in none of them. */
export function spent(turns: readonly SessionTurn[], now: number): { waited: number; read: number; wrote: number; own: number; client: number } {
  const all = { waited: 0, read: 0, wrote: 0, own: 0, client: 0 }
  turns.forEach((t, i) => {
    const total = t.wallclock_s ?? Math.max(0, now - t.started_at), read = counts(t).read ?? 0, first = Math.min(total, t.first_token_s ?? total)
    const own = (t.steps ?? []).reduce((n, s) => n + (s.ms === null ? Math.max(0, total - s.at_s) : s.ms / 1000), 0)
    all.read += Math.min(read, first); all.waited += Math.max(0, first - read); all.own += own; all.wrote += Math.max(0, total - first - own)
    const before = turns[i - 1]
    if (before?.finished_at && t.fresh?.length && t.fresh.every((f) => f.role === "tool")) all.client += Math.max(0, t.started_at - before.finished_at)
  })
  return all
}

/** The requests that are there, with those of a new look over them. */
export function merged(had: readonly SessionTurn[], got: readonly SessionTurn[]): SessionTurn[] {
  const all = new Map(had.map((t) => [t.id, t]))
  for (const t of got) all.set(t.id, t)
  return [...all.values()].sort((a, b) => a.started_at - b.started_at || (a.id < b.id ? -1 : 1))
}
/** From when on to ask again: behind the last request before the first that still runs. */
export function since(turns: readonly SessionTurn[]): number {
  const open = turns.findIndex((t) => isLive(t))
  return (open < 0 ? turns.at(-1) : turns[open - 1])?.started_at ?? 0
}
export const titleOf = (s: Pick<Session, "title">): string => s.title || "No question in words"
