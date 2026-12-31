// The conversation as both the page and the quick chat show it. Finished messages are memoised. The row being written has the key
// its message will have, so nothing is drawn anew when it is finished: a streaming reply re-renders only that row.
import "./chat.css"
import { Fragment, memo, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type FormEvent, type ReactNode } from "react"
import { flushSync } from "react-dom"
import { IconActivity, IconAdjustmentsHorizontal, IconAlertTriangle, IconArrowDown, IconBan, IconBrain, IconChartBar, IconCheck, IconChevronRight, IconCode, IconColumns3, IconCopy, IconCpu, IconFileText, IconGitFork, IconNotebook, IconPencil, IconPlayerPause, IconRefresh, IconSearch, IconSitemap, IconStack2, IconTool, IconWorld } from "@tabler/icons-react"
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
import { LookedUpList, PassageLines, useLookedUp } from "@/features/knowledge/LookedUp"
import { plain, unheaded } from "@/features/knowledge/lookUp"
import { useShow } from "@/scene/show"
import { Orb } from "./orb"
import { Approval, Code, Questions } from "./cards"
import type { Attachment } from "./attach"
import { copy } from "./copy"
import { FoldLine } from "./context-fold"
import { Worked } from "./engine-tools"
import { Files } from "./files"
import { Markdown } from "./markdown"
import { PERMIT_WORDS } from "./permit"
import { lastUser, type Message, type ToolCall } from "./store"
import { chat, threads, useChat, useThreads } from "./threads"
import { Bubble } from "./stacks"
import { closedIn, partsOf } from "./stretches"
import { INVERSE, isObj, type Obj } from "./tools"
import { running, waiting } from "./waiting"
import { SKILLS } from "./skills"
import { COMPARED, comparedIds, Comparisons } from "./comparisons"
import { changedSomething, parse, toolLine } from "./words"

const QUESTIONS: [typeof IconActivity, string][] = [
  [IconActivity, "What is the engine doing right now?"],
  [IconCpu, "How is the graphics card memory used?"],
  [IconNotebook, "What did the agents note most recently?"],
  [IconStack2, "Which model aliases are there, and what does each add?"],
]

/** Without the engine's tools. */
const PLAIN: [typeof IconActivity, string][] = [
  [IconSitemap, "Draw how a web request travels from the browser to a database, as a diagram."],
  [IconChartBar, "Show the ten most populous countries in a chart, with your best figures."],
  [IconCode, "Write a small clock as one HTML page, with a dark design."],
  [IconFileText, "What can you do with a file that I attach?"],
]

export function Conversation({ compact = false }: { compact?: boolean }) {
  useEffect(() => threads.watch(), [])
  const busy = useChat((s) => s.busy), empty = useChat((s) => !s.messages.length && !s.busy)
  // one that waited goes to its place without a jump
  const question = useChat((s) => s.messages.findLast((m) => m.role === "user" && !m.meta?.waited))
  const { scroller, content, away, jump, onScroll, hold } = useFollow(!empty)
  useLayoutEffect(jump, [question, jump])
  return (
    <div className="relative min-h-0 flex-1">
      <div ref={scroller} tabIndex={-1} onScroll={onScroll} onClickCapture={hold} data-busy={busy || undefined} className={cn("chat-scroll h-full overflow-y-auto outline-none", compact ? "px-3.5" : "-mx-4 px-4")}>
        <div ref={content} className={cn("mx-auto flex w-full max-w-184 flex-col gap-1.5 py-5", compact ? "text-base" : "text-lg", empty && "min-h-full justify-center")}>
          {empty ? <Start compact={compact} /> : <><Rows atEnd={!away} /><Approval /><Questions /><Ending /></>}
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
  const permit = useChat((s) => s.permit), work = useChat((s) => s.work)
  return (
    <div className={cn("text-base", !compact && "flex min-h-full flex-1 flex-col justify-center py-4")}>
      {/* a wide window has it in the panel at the right */}
      {compact ? null : <Sketch className="mx-auto mb-6 block h-40 w-full max-w-120 xl:hidden" />}
      <div className="stagger">
        <div className={cn("flex items-center gap-x-5", compact && "flex-col")}>
          <span className={cn("shrink-0", !compact && "max-sm:hidden")}><Orb state="listening" size={compact ? 56 : 72} /></span>
          <div>
            <h2 className={cn("text-xl font-semibold tracking-tight", compact && "mt-3 text-center")}>{work ? "Ask about this engine" : "Chat with the model"}</h2>
            <p className={cn("mt-1 text-sm text-pretty text-fg-2", compact && "text-center")}>{work ? `It reads the engine's state, notes, aliases and skills, and can change them. ${PERMIT_WORDS[permit]}` : "A plain chat, with the tools, skills and notes of the alias. Switch Engine work on to let the model read and change this engine."}</p>
          </div>
        </div>
        <ul className={cn("mt-6 grid gap-2", !compact && "sm:grid-cols-2")}>
          {(work ? QUESTIONS : PLAIN).map(([Icon, q]) => (
            <li key={q}>
              <button type="button" onClick={() => void chat().send(q)} className="flex h-full min-h-12 w-full items-center gap-3 rounded-md border border-line bg-surface/70 px-3.5 py-2.5 text-left text-fg-2 transition-colors hover:border-line-strong hover:bg-hover hover:text-fg [&_svg]:size-4.5 [&_svg]:shrink-0 [&_svg]:text-fg-3">
                <Icon aria-hidden="true" /><span className="flex-1 text-pretty">{q}</span>
              </button>
            </li>
          ))}
        </ul>
      </div>
    </div>
  )
}

/** So many messages are drawn when a chat opens, and so many more each time the reader comes near the first one. A chat of an alias with context size Infinity can hold thousands. */
const DRAWN = 30
/** Heights of the window. Nearer than `NEAR` to the first message more are drawn; at the end of the chat, what is drawn beyond `FAR` is let go. */
const NEAR = 1, FAR = 6

/** The finished messages, and at the end the row that is still on its way. A message's place counts from the start of the chat, also while that is not here yet (`before`). */
function Rows({ atEnd }: { atEnd: boolean }) {
  const messages = useChat((s) => s.messages), missing = useChat((s) => s.before), before = missing ?? 0, busy = useChat((s) => s.busy || s.before !== null)
  // which kind of row is on its way; what is in it, that row asks for itself
  const live = useChat((s) => (!s.live || s.cards.length || s.questions ? "" : s.live.tool ? "tool" : "reply"))
  const [confirm, setConfirm] = useState<{ run(): void } | null>(null)
  const end = before + messages.length, [start, setStart] = useState(Math.max(before, end - DRAWN)), top = useRef<HTMLDivElement>(null)
  // an edit or another version of the chat can make it shorter than where the drawing began
  const from = Math.max(before, Math.min(start, end - DRAWN))
  const [first] = useState(end)   // what was there when the page opened does not come in again
  const asked = lastUser(messages), at = before + asked, answer = before + messages.findLastIndex((m, i) => i > asked && m.role === "assistant" && !!m.content && !m.tool_calls)
  const calls = new Map<string, ToolCall>()
  const rows = messages.map((m, at) => {
    const i = before + at
    for (const c of m.tool_calls ?? []) calls.set(c.id, c)
    const call = m.role === "tool" ? calls.get(m.tool_call_id ?? "") : undefined
    return { m, i, call }
  })
  // asking again after a change could make the change twice
  const again = useCallback((at: number, go: () => void) => {
    const { messages, before } = chat().get(), calls = new Map(messages.flatMap((m) => m.tool_calls ?? []).map((c) => [c.id, c.function.name]))
    const changed = messages.slice(Math.max(0, at - (before ?? 0) + 1)).some((m) => m.role === "tool" && !m.meta?.skills && calls.has(m.tool_call_id ?? "") && changedSomething(calls.get(m.tool_call_id ?? "")!, m.content))
    if (changed) setConfirm({ run: go })
    else go()
  }, [])
  const left = useThreads((t) => t.fork?.at)
  useEffect(() => {
    if (!atEnd) return
    const box = top.current!.closest(".chat-scroll")!, t = requestAnimationFrame(() => { if (box.scrollTop > FAR * box.clientHeight) setStart(end - DRAWN) })
    return () => cancelAnimationFrame(t)
  }, [atEnd, end])
  // asked anew after every portion: a few low rows may not be enough
  useEffect(() => {
    if (from <= before) return
    const box = top.current!.closest(".chat-scroll")!
    const seen = new IntersectionObserver(([e]) => {
      if (!e.isIntersecting) return
      const below = box.scrollHeight - box.scrollTop
      flushSync(() => setStart(Math.max(before, from - DRAWN)))
      box.scrollTop = box.scrollHeight - below       // what the reader looks at stays where it is
    }, { root: box, rootMargin: `${NEAR * 100}% 0px 0px` })
    seen.observe(top.current!)
    return () => seen.disconnect()
  }, [from, before])
  return (
    <>
      <div ref={top}>{missing && from === before ? <p className="py-1.5 text-center text-sm text-fg-3">Loading earlier messages…</p> : null}</div>
      {[
        ...rows.slice(from - before).flatMap(({ m, i, call }) => [
          i === left ? <ForkSign key="fork" /> : null,
          m.role === "user" ? <Question key={i} at={i} text={m.content} files={m.files} fresh={i >= first} again={again} />
          : m.role === "tool" ? (m.meta?.skills ? <LoadedRow key={i} skills={m.meta.skills} /> : call ? <ToolRow key={i} message={m} call={call} fresh={i >= first} /> : null)
          : <Reply key={i} message={m} last={i === answer && !busy} at={at} again={i === answer && !busy ? again : undefined} />]),
        live === "tool" ? <ToolRow key={end} fresh /> : live ? <Reply key={end} last={false} /> : null,
      ]}
      <Confirm open={!!confirm} onOpenChange={(o) => { if (!o) setConfirm(null) }} title="Ask again?" danger={false} action="Ask again"
        description="What came after this question made changes. They stay in place, and asking again may make them a second time." onConfirm={() => { confirm?.run() }} />
    </>
  )
}

/** `at`: the question's place. */
type Again = (at: number, run: () => void) => void
const quiet = "opacity-0 transition-opacity group-focus-within:opacity-100 group-hover:opacity-100 pointer-coarse:opacity-100"

/** The place where a fork left its main chat. */
function ForkSign() {
  const main = useThreads((t) => t.fork?.main ?? ""), title = useThreads((t) => t.rows.find((r) => r.id === main)?.title)
  if (!title) return null
  return (
    <p className="flex items-center gap-2 py-1.5 text-sm text-fg-3">
      <IconGitFork aria-hidden="true" className="size-4 shrink-0" /><span className="shrink-0">Forked from</span>
      <a href={`#/chat/${main}`} title={title} onClick={(e) => { if (e.ctrlKey || e.metaKey || e.shiftKey) return; e.preventDefault(); void threads.open(main) }} className="truncate rounded-sm text-fg-2 underline underline-offset-3 hover:text-fg">{title}</a>
      <i aria-hidden="true" className="h-px min-w-4 flex-1 bg-line" />
    </p>
  )
}

/** Any question can be edited: it is asked in a new chat that forks off there. */
const Question = memo(function Question({ at, text, files, fresh, again }: { at: number; text: string; files?: Attachment[]; fresh: boolean; again: Again }) {
  const [edit, setEdit] = useState<string | null>(null)
  if (edit !== null) {
    const submit = (e?: FormEvent) => {
      e?.preventDefault()
      if (!edit.trim() && !files) return
      if (edit === text) return setEdit(null)
      again(at, () => { setEdit(null); void threads.fork(at, text, edit) })
    }
    return (
      <form onSubmit={submit} className="flex flex-col gap-2">
        {files ? <Files files={files} /> : null}
        <Textarea aria-label="Edit your question" autoFocus rows={3} value={edit} onChange={(e) => setEdit(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Escape") { e.preventDefault(); setEdit(null) }
            if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) { e.preventDefault(); submit() }
          }} />
        <div className="flex flex-wrap items-center justify-end gap-2"><span className="mr-auto text-sm text-fg-3">Asked in a fork; this chat stays as it is.</span><Button size="sm" onClick={() => setEdit(null)}>Cancel</Button><Button size="sm" type="submit" variant="primary" disabled={!edit.trim() && !files}>Send</Button></div>
      </form>
    )
  }
  return (
    <div className={cn("group flex items-start justify-end gap-1 py-1.5", fresh && "arrive")}>
      <div className={cn("flex shrink-0 pt-1.5", quiet)}>
        {text ? <IconButton label="Copy question" size="sm" onClick={() => void copy(text)}><IconCopy /></IconButton> : null}
        <IconButton label="Edit question" size="sm" onClick={() => setEdit(text)}><IconPencil /></IconButton>
      </div>
      <div className="flex max-w-[80%] min-w-0 flex-col items-end gap-2">
        {files ? <Files files={files} className="justify-end" /> : null}
        {text ? <Bubble text={text} /> : null}
      </div>
    </div>
  )
})

/** A reply: a finished message, or without one the reply that is being written. */
const Reply = memo(function Reply({ message, last, at = 0, again }: { message?: Message; last: boolean; /** Of its question. */ at?: number; again?: Again }) {
  const live = useChat((s) => (message ? null : s.live))
  const { content = "", reasoning_content: reasoning = "", tool_calls, meta }: Partial<Message> = message ?? { content: live?.content, reasoning_content: live?.reasoning, meta: { thought: live?.thought, steps: live?.steps, order: live?.order, fold: live?.fold, guard: live?.guard } }
  const steps = meta?.steps, parts = useMemo(() => partsOf(content, reasoning, steps ?? [], meta?.order), [content, reasoning, steps, meta?.order])
  const closed = closedIn(parts, meta?.guard)
  if (!content && !reasoning && !steps) return message ? null : <Waiting />
  return (
    <div className={cn("group flex min-w-0 flex-col gap-1.5", content ? "pb-1" : "chat-step")}>
      {meta?.fold ? <FoldLine fold={meta.fold} /> : null}
      {parts.map((p, i) => {
        const now = !message && i === parts.length - 1, one = parts.length === 1, running = now && !p.content && (one ? meta?.thought : p.to) === undefined
        const seconds = one ? meta?.thought : p.to !== undefined && p.from !== undefined ? p.to - p.from : undefined
        return (
          <Fragment key={i}>
            {p.steps.length ? <Worked reasoning={p.reasoning} steps={p.steps} from={p.from} to={p.to} running={running} open={!message} thinks={(t) => <Thinking {...t} />} /> : p.reasoning.trim() ? <Thinking text={p.reasoning} seconds={seconds} running={running} /> : null}
            {closed.has(i) ? <p className="text-sm text-pretty text-fg-3">The loop guard closed the thinking here: it repeated itself.</p> : null}
            {p.content.trim() ? <Markdown text={p.content} writing={now} /> : null}
          </Fragment>
        )
      })}
      {meta?.guard?.some((g) => g.did === "answer") ? <p className="text-sm text-pretty text-fg-3">The loop guard ended this reply here: it repeated itself.</p> : null}
      {meta?.cut ? <p className="text-sm text-fg-3">You interrupted this reply.</p> : null}
      {meta?.partial ? <p className="text-sm text-fg-3">This reply was not finished.</p> : null}
      {message && content && !tool_calls ? (
        <div className={cn("flex min-h-7.5 flex-wrap items-center gap-x-3", !last && quiet)}>
          <div className="-ml-1.5 flex">
            <IconButton label="Copy reply" size="sm" onClick={() => void copy(content)}><IconCopy /></IconButton>
            {again ? <IconButton label="Ask again" size="sm" onClick={() => again(at, () => void chat().retry())}><IconRefresh /></IconButton> : null}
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
  const open = choice ?? running, so = useSeconds(running), { calls, rest, now } = useLookedUp(text)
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
        <span className="num min-w-0 truncate">{running ? `${now ?? "Thinking"}${so > 1 ? `, ${so} s` : "…"}` : took}</span>
        <IconChevronRight aria-hidden="true" className={cn("transition-transform", open && "rotate-90")} />
      </button>
      <Fold open={open} className="pl-6">
        <div ref={box} className={cn("mt-1 border-l border-line pl-4 text-base text-fg-2", running && "max-h-40 overflow-y-auto")}><Markdown text={rest} writing={running} drawn={false} /></div>
      </Fold>
      <LookedUpList calls={calls} className="mt-1 mb-2 pl-6" />
    </div>
  )
}

function toolIcon(name: string) {
  if (name.includes("comparison")) return <IconColumns3 />
  if (name.startsWith("web_")) return <IconWorld />
  if (name === "search_knowledge") return <IconSearch />
  if (name.includes("note")) return <IconNotebook />
  if (name.includes("skill")) return <IconBrain />
  if (name.startsWith("tool_")) return <IconTool />
  if (name.includes("alias") || name.includes("adapter") || name.includes("lora") || name === "suggest_test_prompts") return <IconStack2 />
  return name === "change_setting" || name.endsWith("engine_settings") ? <IconAdjustmentsHorizontal /> : <IconActivity />
}

const pretty = (json: string) => {
  try { return JSON.stringify(JSON.parse(json), null, 2) } catch { return json }
}


/** The pages or passages a search found, or the page that was read. Titles are a stranger's: plain text. */
function Pages({ name, result }: { name: string; result: Obj }) {
  if (name === "search_knowledge") return <PassageLines className="pl-6" passages={(Array.isArray(result.passages) ? result.passages.filter(isObj) : []).map((p) => ({ heading: String(p.heading || p.title || ""), link: String(p.link ?? ""), source: String(p.source_name ?? ""), date: String(p.date ?? ""), text: plain(unheaded(String(p.text ?? ""), String(p.heading || p.title || ""))) }))} />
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

/** The agent loaded instructions of its own; nothing when they were there already. */
const LoadedRow = ({ skills }: { skills: string[] }) =>
  skills.length ? <p className="chat-step py-1 pl-6 text-sm text-fg-3">Loaded: {skills.map((n) => SKILLS[n]?.title ?? n).join(", ")}</p> : null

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
    try { await chat().undo(message!) } catch (e) { toast(`Undo failed: ${(e as Error).message}`, { tone: "err" }) } finally { setUndoing(false) }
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
      {message?.meta?.by && line.tone !== "failed" ? <p className="pl-6 text-sm text-fg-3">{message.meta.by === "auto" ? (name === "web_fetch" ? "Read without asking: the address fits your question." : "Ran without asking: you had asked for it.") : "Ran without asking: approvals are off."}</p> : null}
      {message?.meta?.screened === "unsure" ? <p className="pl-6 text-sm text-fg-3">This text may hold orders to the assistant. You are asked before it changes anything.</p> : null}
      <Pages name={name} result={result} />
      {COMPARED.has(name) && line.tone === "ok" ? <Comparisons ids={comparedIds(result)} /> : null}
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

/** How the last turn ended, when it did not end with a reply. */
function Ending() {
  const notice = useChat((s) => s.notice), busy = useChat((s) => s.busy)
  const open = useChat((s) => { const m = s.messages.at(-1); return !!m && (m.role !== "assistant" || !m.content) })
  if (busy) return null
  const retry = <Button size="sm" onClick={() => void chat().resume()}><IconRefresh />Retry</Button>
  if (notice?.failed) return <ErrorNote action={retry}>{notice.text}</ErrorNote>
  if (!notice && !open) return null
  return (
    <div role="status" className="flex flex-wrap items-center gap-3 text-sm text-fg-3">
      <span>{notice?.text ?? "This question has no reply yet."}</span>
      {open ? retry : null}
    </div>
  )
}
