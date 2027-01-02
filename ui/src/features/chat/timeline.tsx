// The calls of this chat's tools beside the conversation, as a timeline: what is at work on top, then the newest and down into the past (tree.ts).
import { useEffect, useLayoutEffect, useMemo, useRef, useState, type ReactNode } from "react"
import { IconAlertTriangle, IconArrowUp, IconBan, IconCheck, IconChevronRight, IconClock, IconMessage, IconPlayerStop, IconPoint, IconQuestionMark, IconRotateClockwise2 } from "@tabler/icons-react"
import { cn } from "cn"

import { Button } from "@/components/ui/button"
import { Modal } from "@/components/ui/overlay"
import { Panel } from "@/components/ui/panel"
import { Given, Output } from "@/features/requests/Content"
import { gist } from "@/features/requests/trace"
import { duration, int } from "@/lib/format"
import { useNow } from "@/lib/useNow"
import { wordsFor } from "./engine-tools"
import type { Job } from "./folder"
import { STEP } from "./panels"
import { useChat } from "./threads"
import { active, DOING, past, type Call, type Doing, type Row } from "./trace"
import { AT_ONCE, failedOf, fitting, isTall, placesOf, treeOf, type Node, type Parent, type Sum } from "./tree"

const MARK: Record<Doing, ReactNode> = {
  approval: <IconQuestionMark className="text-warn" />, answer: <IconQuestionMark className="text-warn" />, running: <IconRotateClockwise2 className="text-ember" />, background: <IconRotateClockwise2 className="text-read" />,
  queued: <IconClock className="text-fg-3" />, done: <IconCheck className="text-ok" />, failed: <IconAlertTriangle className="text-err" />, declined: <IconBan className="text-fg-3" />, stopped: <IconPlayerStop className="text-fg-3" />, ended: <IconPlayerStop className="text-fg-3" />,
}
/** A line is 28 px and the closed panel has so many; a node of two lines takes two, so the panels below it do not jump with each call. In one list stand at most MANY nodes. */
const LINES = 11, MANY = 200
/** With more calls than these the panel keeps its height while the reply runs: the steps that open and close in it would move the panels below. */
const FEW = 6

function Took({ call }: { call: Call }) {
  const now = useNow(call.since ? 1 : 3600), s = call.since ? Math.max(0, Math.round(now - call.since / 1000)) : call.seconds
  return <span className="num shrink-0 text-sm text-fg-3">{s === undefined || s < (call.since ? 1 : 0.1) ? "" : duration(s).replace(/\.0 s$/, " s")}</span>
}

const about = (c: Call): string => (c.own ? wordsFor({ tool: `internal_${c.name}`, args: c.args }, false).about || gist(c.args) : c.line ?? "")

function CallWindow({ call, onClose }: { call: Call | undefined; onClose(): void }) {
  const [kept, setKept] = useState(call)
  if (call && call !== kept) setKept(call)        // it stays while the window closes
  return (
    <Modal open={!!call} onOpenChange={(o) => { if (!o) onClose() }} title={<span className="[overflow-wrap:anywhere]">{kept?.name}</span>} description={kept ? [DOING[kept.doing], kept.exit ? `exit ${kept.exit}` : "", kept.seconds !== undefined ? duration(kept.seconds) : ""].filter(Boolean).join(", ") : ""} size="large">
      {kept ? (
        <div className="grid gap-2.5">
          <Given name={kept.own ? `internal_${kept.name}` : kept.name} raw={kept.args} />
          {kept.result !== undefined ? <Output label={kept.doing === "failed" ? "What went wrong" : "Result"} text={kept.result} cut={kept.cut} />
            : <p className="text-sm text-fg-3">{kept.since || kept.doing === "queued" || kept.doing === "approval" || kept.doing === "answer" ? "The result comes when it is done." : kept.doing === "stopped" ? "There is no result." : "It went on beside the reply, and the model was told the result."}</p>}
        </div>
      ) : null}
    </Modal>
  )
}

const calls = (n: number) => `${int(n)} ${n === 1 ? "call" : "calls"}`
const time = (s: number) => (s < 0.1 ? "" : duration(s).replace(/\.0 s$/, " s"))
const ROW = "-mx-1.5 flex w-[calc(100%+0.75rem)] items-start gap-2 rounded-md px-1.5 text-left text-sm transition-colors hover:bg-hover [&>svg]:mt-0.5 [&>svg]:size-4 [&>svg]:shrink-0"

function CallRow({ call, tall, onOpen }: { call: Call; tall: boolean; onOpen(key: string): void }) {
  const what = about(call), word = call.exit ? `Exit ${call.exit}` : DOING[call.doing]
  const tone = call.doing === "failed" ? "text-err" : call.doing === "approval" || call.doing === "answer" || call.exit ? "text-warn" : undefined
  return (
    <button type="button" data-row onClick={() => onOpen(call.key)} className={cn(ROW, tall ? "h-14 py-2" : "h-7 py-1")}>
      {call.exit ? <IconAlertTriangle className="text-warn" /> : MARK[call.doing]}
      <span className="min-w-0 flex-1">
        <span className="flex items-baseline gap-1.5">
          <span className={cn("truncate font-medium", tall ? "flex-1" : "max-w-[65%] shrink-0")}>{call.name}</span>
          {tall ? null : <span className="min-w-0 flex-1 truncate text-fg-3" title={what}>{!tone ? <span className="sr-only">{word} </span> : <span className={tone}>{word} </span>}{what}</span>}
          <Took call={call} />
        </span>
        {tall ? <span className="block truncate text-fg-3" title={what}><span className={tone}>{word}</span>{what ? ` · ${what}` : ""}</span> : null}
      </span>
    </button>
  )
}

const TOLD = { repeat: "Told that the call repeats itself", remind: "Reminded of its open steps" }
const SumLine = ({ sum }: { sum: Sum }) => <span className="num block truncate text-fg-3">{calls(sum.calls)}{sum.failed ? <> · <span className="text-err">{int(sum.failed)} failed</span></> : null}{time(sum.seconds) ? ` · ${time(sum.seconds)}` : ""}</span>
const Chevron = ({ open }: { open: boolean }) => <IconChevronRight aria-hidden="true" className={cn("size-3.5 shrink-0 self-center text-fg-3 transition-transform", open && "rotate-90")} />

/** What has others under it: a step, an earlier question, or a run of one tool. */
function ParentRow({ node, open, onToggle }: { node: Exclude<Node, { kind: "row" }>; open: boolean; onToggle(): void }) {
  const tall = isTall(node), same = node.kind === "same", mark = same ? MARK.done : node.stuck ? MARK.failed : node.kind === "question" ? <IconMessage className="text-fg-3" /> : STEP[node.state ?? "done"].icon
  const inside = same || node.nodes.length > 0, right = same ? time(node.seconds) : tall ? "" : calls(node.sum.calls)
  const words = (
    <>
      {mark}
      <span className="min-w-0 flex-1">
        <span className="flex items-baseline gap-1.5">
          {same ? <span className="min-w-0 truncate"><span className="font-medium">{node.name}</span> <span className="num text-fg-3">×{int(node.calls.length)}</span></span>
            : <span className={cn("min-w-0 truncate", node.kind === "question" ? "text-fg-2" : "font-medium")} title={node.text}>{node.kind === "question" ? <span className="sr-only">Earlier question: </span> : <span className="sr-only">Step, {STEP[node.state ?? "done"].said}: </span>}{node.text}</span>}
          {inside ? <Chevron open={open} /> : null}
          {right ? <span className="num ml-auto shrink-0 pl-1 text-fg-3" title={same ? undefined : time(node.sum.seconds)}>{right}</span> : null}
        </span>
        {tall && !same ? <SumLine sum={node.sum} /> : null}
      </span>
    </>
  )
  const size = tall ? "h-14 pt-3 pb-1" : "h-7 py-1"
  return inside ? <button type="button" data-row aria-expanded={open} onClick={onToggle} className={cn(ROW, size)}>{words}</button> : <p data-row className={cn(ROW, size, "hover:bg-transparent")}>{words}</p>
}

interface Doings { isOpen(n: Node): boolean; toggle(n: Node, el: Element | null): void; onOpen(key: string): void }
function Nodes({ nodes, label, ...on }: { nodes: Node[]; label?: string } & Doings) {
  return (
    <ul aria-label={label} className={cn(!label && "pl-3.5")}>
      {nodes.slice(0, MANY).map((n) => <NodeItem key={n.key} node={n} {...on} />)}
      {nodes.length > MANY ? <li className="truncate py-1 pl-6 text-sm text-fg-3">{int(nodes.length - MANY)} older ones are in the conversation</li> : null}
    </ul>
  )
}
function NodeItem({ node: n, ...on }: { node: Node } & Doings) {
  const open = n.kind !== "row" && on.isOpen(n), inner: Node[] = !open ? [] : n.kind === "same" ? n.calls.map((row) => ({ kind: "row", key: row.key, row })) : (n as Parent).nodes, item = useRef<HTMLLIElement>(null)
  return (
    <li ref={item} className="trace-node min-w-0" data-tall={isTall(n) ? n.kind : undefined} data-branch={n.kind === "row" && "doing" in n.row && n.row.doing === "background" ? "" : undefined}>
      {n.kind !== "row" ? <ParentRow node={n} open={open} onToggle={() => on.toggle(n, item.current!.querySelector("[data-row]"))} />
        : "told" in n.row ? <p data-row className={cn(ROW, "h-7 py-1 text-fg-3 hover:bg-transparent")} title={TOLD[n.row.told]}><IconPoint /><span className="min-w-0 truncate">{TOLD[n.row.told]}</span></p> : <CallRow call={n.row} tall={isTall(n)} onOpen={on.onOpen} />}
      {inner.length ? <Nodes nodes={inner} {...on} /> : null}
    </li>
  )
}

/**
 * New calls come in on top. Who has scrolled, or is in the list with the pointer or the keyboard, keeps before the eyes what is there: the rows that are seen are noted after each drawing, and
 * the first that is still there gets its place back. Places are counted in the list, so that what the reader scrolls meanwhile is left alone.
 */
function usePlace(on: boolean) {
  const box = useRef<HTMLDivElement>(null), seen = useRef<{ el: Element; top: number }[]>([])
  const note = (first?: Element | null) => {
    const b = box.current
    if (!b || !on && !first) { seen.current = []; return }
    if (!first && b.scrollTop < 1 && !b.matches(":hover, :focus-within")) { seen.current = []; return }
    const { top, bottom } = b.getBoundingClientRect(), mine = first ?? [...b.querySelectorAll("[data-row]:hover, [data-row]:focus")].at(-1), out: { el: Element; top: number }[] = []
    for (const el of b.querySelectorAll("[data-row]")) { const r = el.getBoundingClientRect(); if (r.top >= bottom) break; if (r.top >= top - 1) out[el === mine ? "unshift" : "push"]({ el, top: r.top - top + b.scrollTop }) }
    seen.current = out
  }
  useLayoutEffect(() => {
    const b = box.current, was = seen.current.find((x) => x.el.isConnected)
    if (on && b && was) { const by = was.el.getBoundingClientRect().top - b.getBoundingClientRect().top + b.scrollTop - was.top; if (Math.abs(by) > 0.5) b.scrollTop += by }
    note()
  })
  return { box, note }
}

/** The calls of its tools. */
export function Trace({ jobs }: { jobs: readonly Job[] }) {
  const messages = useChat((s) => s.messages), steps = useChat((s) => s.live?.steps), tool = useChat((s) => s.live?.tool), began = useChat((s) => s.live?.began), cards = useChat((s) => s.cards), questions = useChat((s) => s.questions), busy = useChat((s) => s.busy)
  const before = useMemo(() => past(messages, jobs), [messages, jobs]), places = useMemo(() => placesOf(messages), [messages]), now = useMemo(() => active({ messages, steps, tool, began, cards, questions, busy }, jobs), [messages, steps, tool, began, cards, questions, busy, jobs])
  const rows = useMemo<Row[]>(() => [...now, ...before], [now, before]), tree = useMemo(() => treeOf(rows, places), [rows, places])
  const [all, setAll] = useState(false), [open, setOpen] = useState(""), [chosen, setChosen] = useState<Record<string, boolean>>({}), [only, setOnly] = useState(""), [known, setKnown] = useState(0), [away, setAway] = useState(false)
  const filter = tree.sum.failed > 0 && only === tree.question, whole = all || filter, total = rows.length, { box, note } = usePlace(whole)
  // at the top everything is seen as it comes; the place is kept before this runs
  useEffect(() => { if ((box.current?.scrollTop ?? 0) <= 4) setKnown(total) }, [box, away, total])
  if (!total) return null
  const isOpen = (n: Node) => filter || (chosen[n.key] ?? (n.kind === "step" && (all || n.state === "in_progress")))
  const nodes: Node[] = filter ? failedOf(tree.nodes) : [...tree.now.map((row) => ({ kind: "row" as const, key: row.key, row, flat: tree.now.length > AT_ONCE })), ...tree.nodes]
  const shown = whole ? { nodes, cut: false } : fitting(nodes, LINES, isOpen), fresh = away ? total - known : 0, hides = shown.cut || tree.nodes.some((n) => n.kind === "step" && !isOpen(n))
  const toggle = (n: Node, el: Element | null) => { note(el); setChosen((c) => ({ ...c, [n.key]: !isOpen(n) })); if (!isOpen(n)) setAll(true) }
  return (
    <Panel title="Tools" note={<span className="num">{calls(tree.sum.calls)}{tree.now.length ? `, ${tree.now.length} at work` : ""}</span>} className="shrink-0 animate-none!" actions={tree.sum.failed ? (
      <Button size="sm" variant="ghost" aria-pressed={filter} className={cn("-mr-2 text-err", filter && "bg-raised")} title={filter ? "Show all again" : "Show only what failed"} onClick={() => setOnly(filter ? "" : tree.question)}><span className="num">{int(tree.sum.failed)} failed</span></Button>) : undefined}>
      <div className="relative">
        <div ref={box} data-still className={cn("-mx-2 px-2", whole ? "max-h-96 overflow-y-auto [overflow-anchor:none]" : (shown.cut || (busy && total > FEW)) && "min-h-77")} onScroll={(e) => { setAway(e.currentTarget.scrollTop > 4); note() }} onPointerEnter={() => note()} onPointerLeave={() => note()} onFocus={() => note()}>
          <Nodes nodes={shown.nodes} label={filter ? "Calls that failed" : "Calls of tools"} isOpen={isOpen} toggle={toggle} onOpen={setOpen} />
        </div>
        {whole && fresh > 0 ? <Button size="sm" className="absolute top-1 left-1/2 -translate-x-1/2 shadow-float" onClick={() => { box.current?.scrollTo({ top: 0 }); note() }}><IconArrowUp /><span className="num">{int(fresh)} new</span></Button> : null}
      </div>
      {!filter && (all || hides) ? <Button size="sm" variant="ghost" className="mt-1 -ml-2" aria-expanded={all} onClick={() => { setAll(!all); setChosen({}); setAway(false) }}>{all ? "Show fewer" : "Show all"}</Button> : null}
      <CallWindow call={rows.find((r): r is Call => r.key === open && "doing" in r)} onClose={() => setOpen("")} />
    </Panel>
  )
}
