// The calls of a chat as a timeline (timeline.tsx): what is at work, then the newest and down into the past, under the step of the to-do list and the question that they were made for. No React.
import type { Message, ToolCall } from "./store"
import { readTodos, TODO_TOOL, type Todo } from "./todo"
import { isActive, urgent, type Call, type Row } from "./trace"
import { parse } from "./words"

type StepState = Todo["state"]
/** `seconds`: of the tools, not of the thinking between them; calls of one round ran together. */
export interface Sum { calls: number; failed: number; seconds: number }
export interface Parent { kind: "step" | "question"; key: string; text: string; state?: StepState; /** A step that is not done, and its latest call failed. In one that is done the model got past what failed. */ stuck?: boolean; sum: Sum; nodes: Node[] }
export type Node = { kind: "row"; key: string; row: Row; /** One of many at work at once. */ flat?: boolean } | { kind: "same"; key: string; name: string; calls: Call[]; seconds: number } | Parent
/** `sum`, `nodes`: of the newest question that has calls, `question` its key; the ones before it are nodes behind them. */
export interface Tree { question: string; sum: Sum; now: Call[]; nodes: Node[] }

interface Place { question: number; step?: { key: string; text: string } }
/** Where the calls of a chat belong: `of` a row's key. */
export interface Places { of(key: string): Place; words(question: number): string; states: Map<string, StepState> }

/** The list of a call never changes, and a long chat is looked through with each new result. */
const lists = new WeakMap<ToolCall, Todo[] | null>()
function listOf(call: ToolCall): Todo[] | null {
  let list = lists.get(call)
  if (list === undefined) {
    const got = readTodos(parse(call.function.arguments))
    lists.set(call, list = typeof got === "string" ? null : got)
  }
  return list
}

export function placesOf(messages: readonly Message[]): Places {
  const at: Place[] = [], inRound = new Map<string, Place>(), states = new Map<string, StepState>()
  let now: Place = { question: -1 }
  for (const [i, m] of messages.entries()) {
    if (m.role === "user") now = { question: i, step: now.step && { ...now.step, key: `${i}t` } }
    at.push(now)
    if (m.role !== "assistant" || !m.tool_calls?.some((c) => c.function.name === TODO_TOOL)) continue
    const worked = new Set<string>()
    for (let j = i + 1; messages[j]?.role === "tool"; j++) if (!messages[j].content.startsWith('{"error"')) worked.add(messages[j].tool_call_id ?? "")
    for (const [k, c] of m.tool_calls.entries()) {
      const list = c.function.name === TODO_TOOL && worked.has(c.id) ? listOf(c) : null
      if (list) {
        for (const t of list) states.set(t.text, t.state)
        const text = list.find((t) => t.state === "in_progress")?.text
        if (text !== now.step?.text) now = { question: now.question, step: text === undefined ? undefined : { key: `${i}c${k}t`, text } }
      }
      inRound.set(`${i}c${k}`, now)
    }
  }
  return {
    of: (key) => inRound.get(key) ?? at[parseInt(key)] ?? now,
    words: (q) => messages[q]?.content.trim().split("\n", 1)[0].slice(0, 120) || "Earlier",
    states,
  }
}

/** So many of the same tool one after another become one node; two are read as quickly as their sum. */
const SAME = 3
const went = (r: Row): r is Call => "doing" in r && r.doing === "done" && !r.exit
const empty = (): Sum => ({ calls: 0, failed: 0, seconds: 0 })
/** `first`: it is the first of its round here. */
const count = (s: Sum, c: Call, first: boolean) => { s.calls++; if (c.doing === "failed") s.failed++; s.seconds += c.round === undefined ? c.seconds ?? 0 : first ? c.round : 0 }

/** `rows`: all of them, the newest first. What is at work stands apart, and keeps its place only so far that no run goes over it. */
export function treeOf(rows: readonly Row[], places: Places): Tree {
  const now: Call[] = [], questions: Parent[] = []
  let question: Parent | undefined, step: Parent | undefined, run: Call[] = [], round = ""
  const close = () => {
    const into = (step ?? question)?.nodes, last = run.at(-1)
    // by its oldest call, so that it is the same node when it grows
    if (into && last) into.push(...(run.length < SAME ? run.map((row) => ({ kind: "row" as const, key: row.key, row })) : [{ kind: "same" as const, key: `${last.key}x`, name: last.name, calls: run, seconds: run.reduce((n, c) => n + (c.seconds ?? 0), 0) }]))
    run = []
  }
  for (const r of rows) {
    const place = places.of(r.key), key = `${place.question}q`
    if (question?.key !== key) { close(); step = undefined; questions.push(question = { kind: "question", key, text: places.words(place.question), sum: empty(), nodes: [] }) }
    if (step?.key !== place.step?.key) {
      close()
      step = place.step && { kind: "step", ...place.step, state: places.states.get(place.step.text), sum: empty(), nodes: [] }
      if (step) question.nodes.push(step)
    }
    if ("doing" in r) {
      const of = r.key.split(".", 1)[0], first = of !== round
      if (r.round !== undefined) round = of
      count(question.sum, r, first)
      if (step) {
        if (!step.sum.calls) step.stuck = step.state !== "done" && r.doing === "failed"
        count(step.sum, r, first)
      }
    }
    if (!went(r) || (run.length && run[0].name !== r.name)) close()
    if (isActive(r)) now.push(r)
    else if (went(r)) run.push(r)
    else (step ?? question).nodes.push({ kind: "row", key: r.key, row: r })
  }
  close()
  const [first, ...before] = questions
  return { question: first?.key ?? "", sum: first?.sum ?? empty(), now: now.sort(urgent), nodes: [...(first?.nodes ?? []), ...before] }
}

/** Only what failed, with the way to it. */
export const failedOf = (nodes: readonly Node[]): Node[] => nodes.flatMap((n): Node[] => {
  if (n.kind === "same" || n.kind === "question") return []
  if (n.kind === "row") return "doing" in n.row && n.row.doing === "failed" ? [n] : []
  const nodes = failedOf(n.nodes)
  return nodes.length ? [{ ...n, nodes }] : []
})

/** More than so many at work at once take a line each: the one that they all wait for must be seen. */
export const AT_ONCE = 3
/** Two lines for what is at work, waits or failed, and for a step that is at it or has such a call; one for all that went well. */
export const isTall = (n: Node): boolean => (n.kind === "row" ? !n.flat && "doing" in n.row && (n.row.doing === "failed" || isActive(n.row)) : n.kind !== "same" && (n.sum.failed > 0 || n.kind === "step" && n.state === "in_progress"))
/** The nodes that fit into so many lines. */
export function fitting(nodes: readonly Node[], lines: number, isOpen: (n: Node) => boolean): { nodes: Node[]; left: number; cut: boolean } {
  const out: Node[] = []
  let left = lines
  for (const n of nodes) {
    const high = isTall(n) ? 2 : 1
    if (high > left) return { nodes: out, left, cut: true }
    left -= high
    if ((n.kind !== "step" && n.kind !== "question") || !isOpen(n)) { out.push(n); continue }
    const inner = fitting(n.nodes, left, isOpen)
    out.push({ ...n, nodes: inner.nodes })
    left = inner.left
    if (inner.cut) return { nodes: out, left, cut: true }
  }
  return { nodes: out, left, cut: false }
}
