// The conversation as both the page and the quick chat show it. Finished messages are memoised. The row being written has the key
// its message will have, so nothing is drawn anew when it is finished: a streaming reply re-renders only that row.
import "./chat.css"
import { memo, useCallback, useEffect, useLayoutEffect, useRef, useState, type FormEvent, type ReactNode } from "react"
import {
  IconActivity, IconAdjustmentsHorizontal, IconAlertTriangle, IconArrowDown, IconBan, IconBrain, IconCheck,
  IconChevronRight, IconCopy, IconCpu, IconNotebook, IconPencil, IconPlayerPause, IconRefresh, IconStack2, IconWorld,
} from "@tabler/icons-react"
import { cn } from "cn"

import { useEngine } from "@/app/engine"
import { Progress } from "@/components/motion"
import { still } from "@/components/motion/clock"
import { Button, IconButton } from "@/components/ui/button"
import { Textarea } from "@/components/ui/fields"
import { Confirm } from "@/components/ui/overlay"
import { ErrorNote } from "@/components/ui/panel"
import { toast } from "@/components/ui/toast"
import { Sketch } from "@/scene/sketch-view"
import { duration, fixed, int } from "@/lib/format"
import { useShow } from "@/scene/show"
import { Orb } from "./orb"
import { chatStatus } from "./status"
import { chat, lastUser, useChat, type Message, type ToolCall } from "./store"
import { createStream } from "./stream"
import { INVERSE, isObj, type Obj } from "./tools"
import { running, waiting } from "./waiting"
import { changedSomething, parse, toolLine } from "./words"

const QUESTIONS: [typeof IconActivity, string][] = [
  [IconActivity, "What is the engine doing right now?"],
  [IconCpu, "How is the graphics card memory used?"],
  [IconNotebook, "What did the agents note most recently?"],
  [IconStack2, "Which model aliases are there, and what does each add?"],
]

export function Conversation({ compact = false }: { compact?: boolean }) {
  useEffect(() => chatStatus.watch(), [])
  const busy = useChat((s) => s.busy), empty = useChat((s) => !s.messages.length && !s.busy)
  const question = useChat((s) => s.messages[lastUser(s.messages)])
  const { scroller, content, away, jump, onScroll, hold } = useFollow(!empty)
  useLayoutEffect(jump, [question, jump])
  return (
    <div className="relative min-h-0 flex-1">
      <div ref={scroller} tabIndex={-1} onScroll={onScroll} onClickCapture={hold} data-busy={busy || undefined} className={cn("chat-scroll h-full overflow-y-auto outline-none", compact ? "px-3.5" : "-mx-4 px-4")}>
        <div ref={content} className={cn("mx-auto flex w-full max-w-184 flex-col gap-1.5 py-5", compact ? "text-base" : "text-lg", empty && "min-h-full justify-center")}>
          {empty ? <Start compact={compact} /> : <><Rows /><Approval /><Ending /></>}
        </div>
      </div>
      {away ? <Button size="sm" className="arrive absolute inset-x-0 bottom-2 mx-auto w-fit shadow-float" onClick={() => { jump(); scroller.current?.focus({ preventScroll: true }) }}><IconArrowDown />Latest</Button> : null}
    </div>
  )
}

/** Keeps the end in view while the reader is there. Whoever scrolls up stays where they are. No gliding: it doubled what a streamed answer costs to paint. */
function useFollow(on: boolean) {
  const scroller = useRef<HTMLDivElement>(null), content = useRef<HTMLDivElement>(null)
  const following = useRef(true), top = useRef(0)
  const [away, setAway] = useState(false)
  const active = useRef(on)
  useLayoutEffect(() => { active.current = on }, [on])
  const toEnd = () => { const el = scroller.current; if (el && active.current) el.scrollTop = el.scrollHeight }
  const jump = useCallback(() => { following.current = true; setAway(false); toEnd() }, [])
  useEffect(() => {
    const observer = new ResizeObserver(() => { if (following.current) toEnd() })
    observer.observe(content.current!)
    observer.observe(scroller.current!)
    return () => observer.disconnect()
  }, [])
  const onScroll = () => {
    const el = scroller.current!
    if (el.scrollHeight - el.scrollTop - el.clientHeight < 32) following.current = true
    else if (el.scrollTop < top.current) following.current = false
    top.current = el.scrollTop
    setAway(!following.current)
  }
  // opening a fold must not push its own header out of view
  const hold = (e: { target: EventTarget }) => { if ((e.target as Element).closest("[aria-expanded]")) following.current = false }
  return { scroller, content, away, jump, onScroll, hold }
}

function Start({ compact }: { compact: boolean }) {
  return (
    <div className={cn("text-base", !compact && "flex min-h-full flex-1 flex-col justify-center py-4")}>
      {/* a wide window has it in the panel at the right */}
      {compact ? null : <Sketch className="mx-auto mb-6 block h-40 w-full max-w-120 xl:hidden" />}
      <div className="stagger">
        <div className={cn("flex items-center gap-x-5", compact && "flex-col")}>
          <span className={cn("shrink-0", !compact && "max-sm:hidden")}><Orb state="listening" size={compact ? 56 : 72} /></span>
          <div>
            <h2 className={cn("text-xl font-semibold tracking-tight", compact && "mt-3 text-center")}>Ask about this engine</h2>
            <p className={cn("mt-1 text-sm text-pretty text-fg-2", compact && "text-center")}>It reads the engine's state, notes, aliases and skills. It changes notes, aliases and the strength or bits of an adapter at once, until a page or a dataset was read: from then on it asks before every change. It always asks before it changes a setting, deletes an alias, or adds or removes an adapter.</p>
          </div>
        </div>
        <ul className={cn("mt-6 grid gap-2", !compact && "sm:grid-cols-2")}>
          {QUESTIONS.map(([Icon, q]) => (
            <li key={q}>
              <button type="button" onClick={() => void chat.send(q)} className="flex h-full min-h-12 w-full items-center gap-3 rounded-md border border-line bg-surface/70 px-3.5 py-2.5 text-left text-fg-2 transition-colors hover:border-line-strong hover:bg-hover hover:text-fg [&_svg]:size-4.5 [&_svg]:shrink-0 [&_svg]:text-fg-3">
                <Icon aria-hidden="true" /><span className="flex-1 text-pretty">{q}</span>
              </button>
            </li>
          ))}
        </ul>
      </div>
    </div>
  )
}

/** The finished messages, and at the end the row that is still on its way. */
function Rows() {
  const messages = useChat((s) => s.messages), busy = useChat((s) => s.busy)
  // which kind of row is on its way; what is in it, that row asks for itself
  const live = useChat((s) => (!s.live || s.approval ? "" : s.live.tool ? "tool" : "reply"))
  const [confirm, setConfirm] = useState<{ run(): void } | null>(null)
  const [first] = useState(messages.length)   // what was there when the page opened does not come in again
  const at = lastUser(messages), answer = messages.findLastIndex((m, i) => i > at && m.role === "assistant" && !!m.content && !m.tool_calls)
  const calls = new Map<string, ToolCall>()
  const rows = messages.map((m, i) => {
    for (const c of m.tool_calls ?? []) calls.set(c.id, c)
    const call = m.role === "tool" ? calls.get(m.tool_call_id ?? "") : undefined
    return { m, i, call }
  })
  const changed = rows.some(({ m, i, call }) => i > at && !!call && changedSomething(call.function.name, m.content))
  // asking again after a change could make the change twice
  const again = (go: () => void) => (changed ? setConfirm({ run: go }) : go())
  return (
    <>
      {[
        ...rows.map(({ m, i, call }) =>
          m.role === "user" ? <Question key={i} text={m.content} fresh={i >= first} again={i === at && !busy ? again : undefined} />
          : m.role === "tool" ? (call ? <ToolRow key={i} message={m} call={call} fresh={i >= first} /> : null)
          : <Reply key={i} message={m} last={i === answer && !busy} again={i === answer && !busy ? again : undefined} />),
        live === "tool" ? <ToolRow key={messages.length} fresh /> : live ? <Reply key={messages.length} last={false} /> : null,
      ]}
      <Confirm open={!!confirm} onOpenChange={(o) => { if (!o) setConfirm(null) }} title="Ask again?" danger={false} action="Ask again"
        description="This answer made changes. They stay in place, and asking again may make them a second time." onConfirm={() => { confirm?.run() }} />
    </>
  )
}

type Again = (run: () => void) => void
const quiet = "opacity-0 transition-opacity group-focus-within:opacity-100 group-hover:opacity-100 pointer-coarse:opacity-100"

/** Copies on plain http too, where the clipboard API does not exist. */
async function copy(text: string) {
  try {
    if (navigator.clipboard) await navigator.clipboard.writeText(text)
    else {
      const area = Object.assign(document.createElement("textarea"), { value: text })
      document.body.append(area)
      area.select()
      const ok = document.execCommand("copy")
      area.remove()
      if (!ok) throw new Error("refused")
    }
    toast("Copied")
  } catch {
    toast("The browser did not allow copying. Select the text and copy it by hand.", { tone: "err" })
  }
}

/** The last question can be edited and sent again. */
const Question = memo(function Question({ text, fresh, again }: { text: string; fresh: boolean; again?: Again }) {
  const [edit, setEdit] = useState<string | null>(null)
  if (edit !== null && again) {
    const submit = (e?: FormEvent) => {
      e?.preventDefault()
      if (!edit.trim()) return
      again(() => { setEdit(null); void chat.editLast(edit) })
    }
    return (
      <form onSubmit={submit} className="flex flex-col gap-2">
        <Textarea aria-label="Edit your question" autoFocus rows={3} value={edit} onChange={(e) => setEdit(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Escape") { e.preventDefault(); setEdit(null) }
            if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) { e.preventDefault(); submit() }
          }} />
        <div className="flex justify-end gap-2"><Button size="sm" onClick={() => setEdit(null)}>Cancel</Button><Button size="sm" type="submit" variant="primary" disabled={!edit.trim()}>Send</Button></div>
      </form>
    )
  }
  return (
    <div className={cn("group flex items-start justify-end gap-1 py-1.5", fresh && "arrive")}>
      <div className={cn("flex shrink-0 pt-1.5", quiet)}>
        <IconButton label="Copy question" size="sm" onClick={() => void copy(text)}><IconCopy /></IconButton>
        {again ? <IconButton label="Edit question" size="sm" onClick={() => setEdit(text)}><IconPencil /></IconButton> : null}
      </div>
      <p className="min-w-0 max-w-[80%] rounded-lg bg-raised px-3.5 py-2 whitespace-pre-wrap [overflow-wrap:anywhere]">{text}</p>
    </div>
  )
})

/** A reply: a finished message, or without one the reply that is being written. */
const Reply = memo(function Reply({ message, last, again }: { message?: Message; last: boolean; again?: Again }) {
  const live = useChat((s) => (message ? null : s.live))
  const { content = "", reasoning_content: reasoning = "", tool_calls, meta }: Partial<Message> = message ?? { content: live?.content, reasoning_content: live?.reasoning, meta: { thought: live?.thought } }
  if (!content && !reasoning) return message ? null : <Waiting />
  return (
    <div className={cn("group flex min-w-0 flex-col gap-1.5", content ? "pb-1" : "chat-step")}>
      {reasoning ? <Thinking text={reasoning} seconds={meta?.thought} running={!message && meta?.thought === undefined} /> : null}
      {content ? <Markdown text={content} writing={!message} /> : null}
      {meta?.partial ? <p className="text-sm text-fg-3">This reply was not finished.</p> : null}
      {message && content && !tool_calls ? (
        <div className={cn("flex min-h-7.5 flex-wrap items-center gap-x-3", !last && quiet)}>
          <div className="-ml-1.5 flex">
            <IconButton label="Copy reply" size="sm" onClick={() => void copy(content)}><IconCopy /></IconButton>
            {again ? <IconButton label="Ask again" size="sm" onClick={() => again(() => void chat.retry())}><IconRefresh /></IconButton> : null}
          </div>
          {meta?.tokens ? <p className="num text-sm text-fg-3">{int(meta.tokens)} tokens{meta.speed ? ` at ${fixed(meta.speed, 0)} tok/s` : ""}</p> : null}
        </div>
      ) : null}
    </div>
  )
})

/** Nothing has come yet: what the engine is at, and how far the prompt is read. */
function Waiting() {
  const { frame } = useEngine(), model = useChat((s) => s.model), show = useShow()
  const [before] = useState(() => running(frame)), { text, part } = waiting(frame, before, model), known = part !== null
  return (
    <div className="flex max-w-88 flex-col gap-2 py-1 text-base text-fg-2">
      <p role="status" className="flex min-h-7 items-center gap-2.5"><Orb state="reading" size={22} />{text}…{known ? <span className="num ml-auto text-sm text-fg-3" aria-hidden="true">{Math.round(part * 100)}%</span> : null}</p>
      {known ? <Progress value={part} label={text} className="bg-read" /> : null}
      {show?.job.state === "paused" ? <p className="flex items-center gap-2 text-sm text-pretty text-fg-3"><IconPlayerPause aria-hidden="true" className="size-4 shrink-0" />The training of “{show.job.name}” stands still meanwhile.</p> : null}
    </div>
  )
}

/** Model text is untrusted: lib/md only ever builds DOM nodes. A growing text is drawn on from where it was. */
const Markdown = memo(function Markdown({ text, writing = false }: { text: string; writing?: boolean }) {
  const box = useRef<HTMLDivElement>(null), stream = useRef<ReturnType<typeof createStream>>(null)
  useLayoutEffect(() => { (stream.current ??= createStream(box.current!)).update(text) }, [text])
  return <div ref={box} data-writing={writing || undefined} className="md" />
})

const fold = "flex min-h-7 max-w-full items-center gap-2 rounded-sm text-left text-sm text-fg-3 transition-colors hover:text-fg [&>svg]:size-4 [&>svg]:shrink-0"

/** What a fold shows. It opens and closes in a short move, and what is closed is not in the page. */
function Fold({ open, className, children }: { open: boolean; className?: string; children: ReactNode }) {
  const [kept, setKept] = useState(open), [wide, setWide] = useState(open)
  if (open && !kept) setKept(true)
  useEffect(() => {
    if (open) { const t = requestAnimationFrame(() => setWide(true)); return () => cancelAnimationFrame(t) }
    setWide(false)
    const t = setTimeout(() => setKept(false), still() ? 0 : 280)
    return () => clearTimeout(t)
  }, [open])
  if (!open && !kept) return null
  return <div inert={!open} className={cn("grid transition-[grid-template-rows,opacity] duration-(--t-move) ease-(--ease-out)", wide && open ? "grid-rows-[1fr]" : "grid-rows-[0fr] opacity-0", className)}><div className="min-h-0 overflow-hidden">{children}</div></div>
}

/** Seconds since this was first shown, for something that may take long. */
function useSeconds(on: boolean): number {
  const [began] = useState(Date.now), [now, setNow] = useState(began)
  useEffect(() => { if (!on) return; const t = setInterval(() => setNow(Date.now()), 1000); return () => clearInterval(t) }, [on])
  return Math.floor((now - began) / 1000)
}

/** Folded once the thinking is over; open while it runs, until the reader chooses. */
function Thinking({ text, seconds, running = false }: { text: string; seconds?: number; running?: boolean }) {
  const [choice, setChoice] = useState<boolean | null>(null), box = useRef<HTMLDivElement>(null)
  const open = choice ?? running, so = useSeconds(running)
  useLayoutEffect(() => {
    const el = box.current
    if (!running || !el) return
    el.scrollTop = el.scrollHeight
  }, [text, running])
  const took = !seconds ? "Thought" : seconds < 60 ? `Thought for ${Math.max(1, Math.round(seconds))} s` : `Thought for ${duration(seconds)}`
  return (
    <div>
      <button type="button" aria-expanded={open} onClick={() => setChoice(!open)} className={cn(fold, running && "text-fg-2")}>
        {running ? <Orb state="thinking" size={18} className="-ml-px" /> : <IconBrain aria-hidden="true" />}
        <span className="num">{running ? `Thinking${so > 1 ? `, ${so} s` : "…"}` : took}</span>
        <IconChevronRight aria-hidden="true" className={cn("transition-transform", open && "rotate-90")} />
      </button>
      <Fold open={open} className="pl-6">
        <div ref={box} className={cn("mt-1 border-l border-line pl-4 text-base text-fg-2", running && "max-h-40 overflow-y-auto")}><Markdown text={text} writing={running} /></div>
      </Fold>
    </div>
  )
}

function toolIcon(name: string) {
  if (name.startsWith("web_")) return <IconWorld />
  if (name.includes("note")) return <IconNotebook />
  if (name.includes("skill")) return <IconBrain />
  if (name.includes("alias") || name.includes("adapter") || name.includes("lora") || name === "suggest_test_prompts") return <IconStack2 />
  return name === "change_setting" || name.endsWith("engine_settings") ? <IconAdjustmentsHorizontal /> : <IconActivity />
}

const pretty = (json: string) => {
  try { return JSON.stringify(JSON.parse(json), null, 2) } catch { return json }
}

function Code({ label, text }: { label: string; text: string }) {
  return (
    <div>
      <p className="mb-1 text-sm text-fg-3">{label}</p>
      <pre tabIndex={0} className="max-h-56 overflow-auto rounded-md bg-raised px-3 py-2 font-mono text-xs whitespace-pre-wrap [overflow-wrap:anywhere]">{text}</pre>
    </div>
  )
}

/** The pages a search found, or the one that was read. Titles are a stranger's: plain text. */
function Pages({ name, result }: { name: string; result: Obj }) {
  const pages = (name === "web_search" && Array.isArray(result.results) ? result.results.filter(isObj) : name === "web_fetch" ? [result] : []).filter((p) => /^https?:\/\//i.test(String(p.url)))
  if (!pages.length) return null
  return (
    <ul aria-label={name === "web_search" ? "Pages found" : "Page read"} className="flex flex-wrap gap-x-4 gap-y-1 pl-6 text-sm">
      {pages.map((p, i) => {
        const host = String(p.url).split("/")[2]
        return (
          <li key={i} className="max-w-full truncate text-fg-3">
            <a href={String(p.url)} title={String(p.url)} target="_blank" rel="noreferrer noopener" className="rounded-sm text-fg-2 underline underline-offset-3 hover:text-fg">{String(p.title || host)}</a> {p.title ? host : null}
          </li>
        )
      })}
    </ul>
  )
}

const NONE: ToolCall = { id: "", type: "function", function: { name: "", arguments: "" } }

/** One call: a line in words while it runs and after it; its input and result on demand; Undo where the change has a way back. Without a message it is the call at work. */
const ToolRow = memo(function ToolRow({ message, call: given, fresh }: { message?: Message; call?: ToolCall; fresh: boolean }) {
  const live = useChat((s) => (message ? null : s.live)), call = given ?? live?.tool ?? NONE, busy = !message
  const [open, setOpen] = useState(false), [undoing, setUndoing] = useState(false), so = useSeconds(busy)
  const { name, arguments: args } = call.function, result = parse(message?.content ?? "")
  const line = toolLine(name, args, busy ? null : result), undone = message?.meta?.undone, last = line.text.lastIndexOf(" ") + 1
  const reversible = !busy && line.tone === "ok" && ((name.startsWith("note_") && typeof result.batch === "string") || (name === "change_setting" && !!INVERSE[String(parse(args).setting)])
    || (name === "set_lora" && !!result.old) || (name === "set_engine_settings" && !!result.undo) || (name === "set_training_config" && isObj(result.old) && Object.keys(result.old).length > 0))
  const undo = async () => {
    setUndoing(true)
    try { await chat.undo(message!) } catch (e) { toast(`Undo failed: ${(e as Error).message}`, { tone: "err" }) } finally { setUndoing(false) }
  }
  if (busy) {
    const facts = [live?.of && live.of > 1 ? `${live.nth} of ${live.of}` : "", so > 1 ? `${so} s` : ""].filter(Boolean).join(", ")
    return (
      <div className="chat-step arrive text-base">
        <p role="status" className="flex min-h-7.5 items-start gap-2 py-1 text-fg">
          <Orb state="tool" size={18} className="-ml-px mt-0.5" /><span className="min-w-0 [overflow-wrap:anywhere]">{line.text}</span>
          {facts ? <span aria-hidden="true" className="num ml-auto shrink-0 text-sm text-fg-3">{facts}</span> : null}
        </p>
      </div>
    )
  }
  return (
    <div className="chat-step text-base">
      <div className="flex items-start gap-2">
        <button type="button" aria-expanded={open} onClick={() => setOpen(!open)} className={cn(fold, "items-start py-1 text-base text-fg-2 [&>svg]:mt-[3px] [&_svg]:size-4", line.tone === "failed" && "text-err hover:text-err", fresh && line.tone === "failed" && "shake")}>
          <span aria-hidden="true" className={cn("relative mt-[3px] shrink-0", line.tone !== "failed" && "text-fg-3")}>
            {fresh && line.tone === "ok" ? <i className="burst absolute -inset-0.5 rounded-full border border-ok" /> : null}
            {line.tone === "failed" ? <IconAlertTriangle /> : line.tone === "declined" ? <IconBan /> : toolIcon(name)}
          </span>
          <span className="min-w-0 [overflow-wrap:anywhere]">
            {line.text.slice(0, last)}
            {/* the fold mark never wraps alone */}
            <span className="whitespace-nowrap">{line.text.slice(last)}<IconChevronRight aria-hidden="true" className={cn("ml-1.5 inline align-[-3px] text-fg-3 transition-transform", open && "rotate-90")} /></span>
          </span>
        </button>
        {reversible && !undone ? <Button size="sm" className="ml-auto" disabled={undoing} onClick={() => void undo()}>Undo</Button> : null}
      </div>
      <Pages name={name} result={result} />
      {undone ? <p role="status" className="flex items-center gap-2 pl-6 text-sm text-fg-3"><IconCheck aria-hidden="true" className="size-4" />{undone}</p> : null}
      <Fold open={open} className="pl-6">
        <div className="mt-1.5 grid gap-2">
          {args && args !== "{}" ? <Code label={`${name} was asked with`} text={pretty(args)} /> : null}
          <Code label={args && args !== "{}" ? "Result" : `${name} answered`} text={pretty(message.content)} />
        </div>
      </Fold>
    </div>
  )
})

function Approval() {
  const change = useChat((s) => s.approval)
  const [shown, setShown] = useState(false)
  if (!change) return null
  return (
    <section aria-label="Approval needed" className="arrive-plate my-2 hud hud-solid p-4 text-base [--tick:linear-gradient(var(--warn),var(--warn))]">
      <p className="flex items-center gap-2.5 font-medium text-warn"><Orb state="approval" size={26} />Waiting for your approval</p>
      <p role="alert" className="mt-2.5 text-lg text-pretty">{change.what}</p>
      {change.details?.length ? <ul className="mt-2 divide-y divide-line text-sm text-fg-2">{change.details.map((d, i) => <li key={i} className="py-1.5 [overflow-wrap:anywhere]">{d}</li>)}</ul> : null}
      {change.code?.map((c, i) => <div key={i} className="mt-2"><Code label={c.label} text={c.text} /></div>)}
      <div className="mt-3 flex flex-wrap items-center gap-2">
        <Button variant="primary" onClick={() => chat.decide(true)}>Approve</Button>
        <Button onClick={() => chat.decide(false)}>Decline</Button>
        {change.path ? <button type="button" aria-expanded={shown} onClick={() => setShown(!shown)} className={cn(fold, "ml-auto")}>
          <IconChevronRight aria-hidden="true" className={cn("transition-transform", shown && "rotate-90")} />Exact request
        </button> : null}
      </div>
      {shown && change.path ? <pre className="mt-2 overflow-x-auto rounded-md bg-raised px-3 py-2 font-mono text-xs">{`POST ${change.path}\n${JSON.stringify(change.body)}`}</pre> : null}
    </section>
  )
}

/** How the last turn ended, when it did not end with a reply. */
function Ending() {
  const notice = useChat((s) => s.notice), busy = useChat((s) => s.busy)
  const open = useChat((s) => { const m = s.messages.at(-1); return !!m && (m.role !== "assistant" || !m.content) })
  if (busy) return null
  const retry = <Button size="sm" onClick={() => void chat.resume()}><IconRefresh />Retry</Button>
  if (notice?.failed) return <ErrorNote action={retry}>{notice.text}</ErrorNote>
  if (!notice && !open) return null
  return (
    <div role="status" className="flex flex-wrap items-center gap-3 text-sm text-fg-3">
      <span>{notice?.text ?? "This question has no reply yet."}</span>
      {open ? retry : null}
    </div>
  )
}
