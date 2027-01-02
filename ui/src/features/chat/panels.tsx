// The panels beside the conversation that are about this chat: its list of steps, the calls of its tools, and its sandbox. Each is there only when it has something to show.
import { lazy, Suspense, useMemo, useState, type ReactNode } from "react"
import { IconAlertTriangle, IconBan, IconCheck, IconChevronRight, IconCircle, IconCircleDot, IconClock, IconFolder, IconMinus, IconPlayerStop, IconQuestionMark, IconRotateClockwise2 } from "@tabler/icons-react"
import { cn } from "cn"

import { Status } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Modal } from "@/components/ui/overlay"
import { Panel } from "@/components/ui/panel"
import { Given, Output } from "@/features/requests/Content"
import { gist } from "@/features/requests/trace"
import { ago, duration, int } from "@/lib/format"
import { useNow } from "@/lib/useNow"
import { sizeWords } from "./attach"
import { canEdit } from "./edit"
import { wordsFor } from "./engine-tools"
import type { Folder, Job } from "./folder"
import { useChat, useThreads } from "./threads"
import { openOf, progress, todosOf, type Todo } from "./todo"
import { active, DOING, past, traceOf, working, type Call, type Doing, type Row } from "./trace"

const FolderFiles = lazy(() => import("./folder-files"))

const STEP: Record<Todo["state"], { icon: ReactNode; said: string; text: string }> = {
  pending: { icon: <IconCircle className="text-fg-3" />, said: "Open", text: "text-fg-2" },
  in_progress: { icon: <IconCircleDot className="text-ember" />, said: "Now", text: "font-medium text-fg" },
  done: { icon: <IconCheck className="text-ok" />, said: "Done", text: "text-fg-3" },
  dropped: { icon: <IconMinus className="text-fg-3" />, said: "Dropped", text: "text-fg-3 line-through" },
}

/** What the model set out to do (todo.ts). It folds when nothing of it is open. */
export function Todos() {
  const messages = useChat((s) => s.messages), list = useMemo(() => todosOf(messages), [messages]), over = !openOf(list).length
  const [choice, setChoice] = useState<{ over: boolean; open: boolean } | null>(null), open = choice?.over === over ? choice.open : !over
  if (!list) return null
  return (
    <Panel title="To do" className="shrink-0 animate-none!" bodyClassName={open ? undefined : "p-0 pb-2"} actions={
      <button type="button" aria-expanded={open} onClick={() => setChoice({ over, open: !open })} className="flex min-h-7.5 items-center gap-1.5 rounded-sm text-sm text-fg-3 transition-colors hover:text-fg">
        <span role="status" className="num">{progress(list)}</span><IconChevronRight aria-hidden="true" className={cn("size-4 transition-transform", open && "rotate-90")} />
      </button>}>
      {open ? (
        <ol aria-label="Steps" tabIndex={0} className="grid max-h-72 gap-1.5 overflow-y-auto text-sm">
          {list.map((t, i) => (
            <li key={i} aria-current={t.state === "in_progress" ? "step" : undefined} className="flex items-start gap-2 [&>svg]:mt-0.5 [&>svg]:size-4 [&>svg]:shrink-0">
              {STEP[t.state].icon}<span className="sr-only">{STEP[t.state].said}: </span><span className={cn("min-w-0 text-pretty [overflow-wrap:anywhere]", STEP[t.state].text)}>{t.text}</span>
            </li>
          ))}
        </ol>
      ) : null}
    </Panel>
  )
}

const MARK: Record<Doing, ReactNode> = {
  approval: <IconQuestionMark className="text-warn" />, answer: <IconQuestionMark className="text-warn" />, running: <IconRotateClockwise2 className="text-ember" />, background: <IconRotateClockwise2 className="text-read" />,
  queued: <IconClock className="text-fg-3" />, done: <IconCheck className="text-ok" />, failed: <IconAlertTriangle className="text-err" />, declined: <IconBan className="text-fg-3" />, stopped: <IconPlayerStop className="text-fg-3" />, ended: <IconPlayerStop className="text-fg-3" />,
}
const FEW = 6, MANY = 200

function Took({ call }: { call: Call }) {
  const now = useNow(call.since ? 1 : 3600), s = call.since ? Math.max(0, Math.round(now - call.since / 1000)) : call.seconds
  return <span className="num shrink-0 text-sm text-fg-3">{s === undefined || s < (call.since ? 1 : 0.1) ? "" : duration(s).replace(/\.0 s$/, " s")}</span>
}

const about = (c: Call): string => (c.own ? wordsFor({ tool: `internal_${c.name}`, args: c.args }, false).about || gist(c.args) : c.line ?? "")

function CallRow({ call, onOpen }: { call: Call; onOpen(key: string): void }) {
  const what = about(call)
  return (
    <button type="button" onClick={() => onOpen(call.key)} className="-mx-2 flex w-[calc(100%+1rem)] items-start gap-2 rounded-md px-2 py-1.5 text-left transition-colors hover:bg-hover [&>svg]:mt-0.5 [&>svg]:size-4 [&>svg]:shrink-0">
      {call.exit ? <IconAlertTriangle className="text-warn" /> : MARK[call.doing]}
      <span className="min-w-0 flex-1">
        <span className="flex items-baseline gap-2"><span className="min-w-0 flex-1 truncate text-sm font-medium">{call.name}</span><Took call={call} /></span>
        <span className="block truncate text-sm text-fg-3" title={what}><span className={cn(call.doing === "failed" ? "text-err" : call.doing === "approval" || call.doing === "answer" || call.exit ? "text-warn" : undefined)}>{call.exit ? `Exit ${call.exit}` : DOING[call.doing]}</span>{what ? ` · ${what}` : ""}</span>
      </span>
    </button>
  )
}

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

/** The calls of its tools, what is at work first. */
export function Trace({ jobs }: { jobs: readonly Job[] }) {
  const messages = useChat((s) => s.messages), steps = useChat((s) => s.live?.steps), tool = useChat((s) => s.live?.tool), began = useChat((s) => s.live?.began), cards = useChat((s) => s.cards), questions = useChat((s) => s.questions), busy = useChat((s) => s.busy)
  const before = useMemo(() => past(messages, jobs), [messages, jobs]), now = useMemo(() => active({ messages, steps, tool, began, cards, questions, busy }, jobs), [messages, steps, tool, began, cards, questions, busy, jobs])
  const rows = useMemo(() => traceOf(now, before), [now, before]), [all, setAll] = useState(false), [open, setOpen] = useState("")
  if (!rows.length) return null
  const at = working(rows), most = Math.max(FEW, at), shown = rows.slice(0, all ? MANY : most)
  return (
    <Panel title="Tools" note={at ? `${at} at work` : undefined} className="shrink-0 animate-none!" actions={rows.length > most ? <Button size="sm" variant="ghost" aria-expanded={all} onClick={() => setAll(!all)}>{all ? "Show fewer" : `Show all ${int(rows.length)}`}</Button> : undefined}>
      <ul aria-label="Calls of tools" className={cn("grid px-2 -mx-2", all ? "max-h-96 overflow-y-auto" : at > FEW && "max-h-96 overflow-y-auto")}>
        {shown.map((r: Row) => <li key={r.key} className="min-w-0">{"told" in r ? <p className="py-1 pl-6 text-sm text-pretty text-fg-3">{r.told === "repeat" ? "It was told that the call repeats itself" : "It was reminded of its open steps"}</p> : <CallRow call={r} onOpen={setOpen} />}</li>)}
        {all && rows.length > MANY ? <li className="py-1 pl-6 text-sm text-fg-3">{int(rows.length - MANY)} older ones are in the conversation.</li> : null}
      </ul>
      <CallWindow call={rows.find((r): r is Call => r.key === open && "doing" in r)} onClose={() => setOpen("")} />
    </Panel>
  )
}

const left = (s: number) => (s <= 0 ? "soon" : s < 3600 ? `in ${Math.max(1, Math.round(s / 60))} min` : `in ${Math.round(s / 3600)} h`)

/** The folder and the programs of this chat on the server. */
export function Sandbox({ folder: f, refresh }: { folder: Folder | undefined; refresh(): void }) {
  const can = useChat(canEdit), chat = useThreads((t) => t.current), now = useNow(10), [open, setOpen] = useState(false)
  if (!f || !(f.exists || can)) return null
  const runs = f.jobs.filter((j) => j.state === "running").length, lines: [string, string][] = [
    ...(f.exists ? [["Files", f.files ? `${f.more ? "more than " : ""}${int(f.files)}, ${sizeWords(f.bytes ?? 0)}` : "none"] as [string, string]] : []),
    ...(typeof f.network === "boolean" ? [["Network", f.network ? "on" : "off"] as [string, string]] : []),
    ...(f.exists ? [["Last used", f.running ? "now" : ago(f.at, now)], ["Cleared", f.running ? "not while it runs" : left((f.until ?? now) - now)]] as [string, string][] : []),
  ]
  return (
    <Panel title="Sandbox" className="shrink-0 animate-none!" actions={<Status tone={f.running ? "ember" : f.exists ? "ok" : "neutral"} live={f.running} className="text-sm">{f.running ? (runs > 1 ? `${runs} running` : "Running") : f.exists ? "Idle" : "Not started"}</Status>}>
      {lines.length ? <dl className="grid grid-cols-2 gap-x-4 gap-y-2">{lines.map(([k, v]) => <div key={k} className="min-w-0"><dt className="text-sm text-fg-3">{k}</dt><dd className="num truncate text-sm" title={v}>{v}</dd></div>)}</dl> : null}
      <Button size="sm" className="mt-3 w-full" onClick={() => setOpen(true)}><IconFolder />Files</Button>
      <Suspense fallback={null}>{open ? <FolderFiles key={chat} chat={chat} folder={f} onChanged={refresh} onClose={() => setOpen(false)} /> : null}</Suspense>
    </Panel>
  )
}
