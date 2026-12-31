/** What the template makes out of a conversation: the prompt, its tokens, and how it differs from the original's. */
import { useEffect, useState } from "react"
import { IconChevronRight } from "@tabler/icons-react"
import { cn } from "cn"

import { ApiError, api } from "@/api/client"
import { url } from "@/api/endpoints"
import { Button } from "@/components/ui/button"
import { Field, Switch } from "@/components/ui/fields"
import { Empty, ErrorNote, Skeleton } from "@/components/ui/panel"
import { Segmented } from "@/components/ui/segmented"
import { Select } from "@/components/ui/select"
import { http, isObj } from "@/features/chat/tools"
import { errorText } from "@/features/models/domain"
import { CodeEditor } from "@/features/script/CodeEditor"
import { useAliases } from "@/features/tools/feed"
import { int } from "@/lib/format"
import { getChat } from "@/lib/storage"
import { Diff } from "./Diff"
import { askedFrom, ORIGINAL, readAsked, type Asked, type Fault, type Rendered, type Sample, type Settings } from "./domain"
import { useSamples } from "./feed"
import { Prompt } from "./Prompt"
import { useLatest } from "./useLatest"
import { visible } from "./turns"

/** What the preview shows; it stays while one goes from template to template. */
export interface View { sample: string; own: string; settings: Partial<Settings>; alias: string; as: "prompt" | "tokens" | "original" }
const OWN = "own"
const START = JSON.stringify({ messages: [{ role: "system", content: "You help in a kitchen." }, { role: "user", content: "How long does rice take?" }] }, null, 2)
let last: View = { sample: "", own: START, settings: {}, alias: "", as: "prompt" }
export function useView(): [View, (to: Partial<View>) => void] {
  const [view, setView] = useState(last)
  return [view, (to) => setView((v) => (last = { ...v, ...to }))]
}
const EFFORTS = ["low", "medium", "high", "xhigh", "max"]
export const faultOf = (e: unknown): Fault => { const d = e instanceof ApiError ? (e.data as { error?: Partial<Fault> } | null)?.error : null; return { message: errorText(e), line: d?.line ?? null, column: d?.column ?? null } }

export function Preview({ source, view, setView, spaces, setSpaces, line, show, goTo }: { source: string; view: View; setView(to: Partial<View>): void; spaces: boolean; setSpaces(on: boolean): void; line: number | null; show: number; goTo(line: number, column?: number): void }) {
  const samples = useSamples().data, sample = samples?.find((s) => s.id === view.sample) ?? samples?.[0], own = view.sample === OWN, read = own ? readAsked(view.own) : null, wrong = read && "wrong" in read ? read.wrong : ""
  const settings: Partial<Settings> = { ...(own ? { thinking: true } : sample?.settings), ...view.settings }
  const asked = own ? (read && "asked" in read ? { request: read.asked } : null) : sample ? { sample: sample.id } : null
  const got = useLatest(asked ? JSON.stringify({ source, ...asked, settings, server_parts: !!view.alias, ...(view.alias ? { alias: view.alias } : {}) }) : null, async (q, signal) => (await api.chatTemplates.render(JSON.parse(q) as Record<string, unknown>, signal)) as Rendered, own ? `${source}\n${view.own}` : source)
  const fault = got.error ? faultOf(got.error) : null, r = got.value
  return (
    <div className="flex h-full min-h-0 flex-col">
      <Choice samples={samples ?? []} sample={sample} own={own} wrong={wrong} view={view} settings={settings} setView={setView} />
      <div className="mt-3 flex flex-wrap items-center gap-x-3 gap-y-2 border-t border-line pt-3">
        <Segmented label="Show as" value={view.as} onChange={(as) => setView({ as })} options={[{ value: "prompt", label: "Prompt" }, { value: "tokens", label: "Tokens", count: r?.count }, { value: "original", label: "Against the original" }]} />
        <label className="flex min-h-7 items-center gap-2 text-sm text-fg-2"><Switch label="Show spaces and line ends" checked={spaces} onCheckedChange={setSpaces} />Spaces</label>
      </div>
      <p role="status" className="num mt-2 min-h-5 text-sm text-fg-3">{r ? <>{int(r.count)} tokens. {r.versus_original.same ? "The same as the original's prompt." : `The original has ${int(r.versus_original.count)}. They differ from character ${int((r.versus_original.first ?? 0) + 1)}.`}</> : null}{got.busy && r ? " Reading the change…" : ""}</p>
      {fault ? <div className="my-2"><ErrorNote action={fault.line ? <Button size="sm" onClick={() => goTo(fault.line!, fault.column ?? 1)}>Go to line {fault.line}</Button> : undefined}>No prompt: {fault.message}{r ? " Below is the last one that worked." : ""}</ErrorNote></div> : null}
      <div className={cn("mt-1 min-h-0 flex-1 overflow-y-auto pr-1 max-lg:overflow-visible", (fault || got.busy) && r && "opacity-60")} tabIndex={0} role="region" aria-label="What comes out">
        {r ? view.as === "tokens" ? <Tokens r={r} /> : view.as === "original" ? <Against r={r} body={got.of} spaces={spaces} /> : <Prompt got={r} spaces={spaces} line={line} show={show} goTo={goTo} />
          : fault || wrong ? null : <div aria-busy="true" className="grid gap-2"><Skeleton className="h-16" /><Skeleton className="h-24" /></div>}
      </div>
    </div>
  )
}

function Choice({ samples, sample, own, wrong, view, settings, setView }: { samples: Sample[]; sample?: Sample; own: boolean; wrong: string; view: View; settings: Partial<Settings>; setView(to: Partial<View>): void }) {
  const aliases = useAliases().data?.aliases ?? [], [open, setOpen] = useState(false), set = (to: Partial<Settings>) => setView({ settings: { ...view.settings, ...to } }), thinking = settings.thinking !== false
  const more = [thinking ? settings.effort ?? "" : "thinking off", settings.preserve_thinking === false ? "old thinking dropped" : "", settings.add_generation_prompt === false ? "no reply begun" : "", view.alias && `as ${view.alias} gets it`].filter(Boolean).join(", ")
  return (
    <div className="flex flex-col gap-2">
      <Select aria-label="Conversation" className="w-full" value={own ? OWN : sample?.id ?? ""} placeholder="Loading…" onChange={(id) => setView({ sample: id, settings: {} })} options={[...samples.map((s) => ({ value: s.id, title: s.title, about: s.about, group: "Samples" })), { value: OWN, title: "Own conversation", about: "Messages and tools as JSON, or taken from one of your chats.", group: "Yours" }]} />
      {own ? <Own text={view.own} wrong={wrong} setText={(own) => setView({ own })} /> : null}
      <details open={open} onToggle={(e) => setOpen(e.currentTarget.open)} className="group">
        <summary className="flex min-h-7 list-none items-center gap-1.5 rounded-sm text-sm text-fg-3 hover:text-fg [&::-webkit-details-marker]:hidden"><IconChevronRight aria-hidden="true" className="size-4 shrink-0 transition-transform group-open:rotate-90" />Settings<span className="truncate text-fg-2">{more || "as the sample has them"}</span></summary>
        <div className="grid gap-3 pt-2 sm:grid-cols-2">
          {([["Thinking", thinking, (on) => set({ thinking: on })], ["Keep old thinking", settings.preserve_thinking !== false, (on) => set({ preserve_thinking: on })], ["Begin the reply", settings.add_generation_prompt !== false, (on) => set({ add_generation_prompt: on })]] as [string, boolean, (on: boolean) => void][]).map(([label, on, change]) => (
            <label key={label} className="flex min-h-7 items-center gap-2.5 text-sm"><Switch label={label} checked={on} onCheckedChange={change} />{label}</label>
          ))}
          <Field label="Effort">{(c) => <Select {...c} className="w-full" disabled={!thinking} value={settings.effort ?? ""} onChange={(effort) => set({ effort: effort || undefined })} options={[{ value: "", title: "None named" }, ...EFFORTS.map((e) => ({ value: e, title: e }))]} />}</Field>
          <Field label="As the server sends it" className="sm:col-span-2" hint={view.alias ? "With its instructions, its notes and the server's own tools." : "The server adds instructions, notes and tools of its own for an alias."}>{(c) => <Select {...c} className="w-full" value={view.alias} onChange={(alias) => setView({ alias })} options={[{ value: "", title: "Only the conversation" }, ...aliases.map((a) => ({ value: a.name, title: a.name }))]} />}</Field>
        </div>
      </details>
    </div>
  )
}

/* ---- a conversation of one's own ---- */

const TOOL = { type: "function", function: { name: "get_weather", description: "The weather of a city, now.", parameters: { type: "object", properties: { city: { type: "string" } }, required: ["city"] } } }
/** What can be put behind the last message, so that nobody has to know the shapes by heart. */
const ADD: { label: string; to(a: Asked): Asked }[] = [
  { label: "User", to: (a) => ({ ...a, messages: [...a.messages, { role: "user", content: "And now?" }] }) },
  { label: "Assistant", to: (a) => ({ ...a, messages: [...a.messages, { role: "assistant", reasoning_content: "What was thought.", content: "What was said." }] }) },
  { label: "Tool call", to: (a) => { const id = `call_${a.messages.length}`; return { ...a, messages: [...a.messages, { role: "assistant", content: "", tool_calls: [{ id, type: "function", function: { name: "get_weather", arguments: { city: "Huế" } } }] }, { role: "tool", tool_call_id: id, content: "31 °C" }] } } },
  { label: "Tool", to: (a) => ({ ...a, tools: [...(a.tools ?? []), TOOL] }) },
]
function Own({ text, wrong, setText }: { text: string; wrong: string; setText(v: string): void }) {
  const read = readAsked(text)
  return (
    <div className="flex flex-col gap-2">
      <div className="h-56 rounded-md border border-line-strong bg-bg"><CodeEditor path="conversation.json" text={text} setText={setText} around={{ files: [], run: "none" }} invalid={!!wrong} /></div>
      {wrong ? <p role="status" className="text-sm text-err">{wrong}</p> : null}
      <div className="flex flex-wrap items-center gap-1.5">
        <span className="text-sm text-fg-3">Add</span>
        {ADD.map((a) => <Button key={a.label} size="sm" disabled={"wrong" in read} onClick={() => { if ("asked" in read) setText(JSON.stringify(a.to(read.asked), null, 2)) }}>{a.label}</Button>)}
        <FromChat take={(asked) => setText(JSON.stringify(asked, null, 2))} />
      </div>
    </div>
  )
}
type ChatRow = { id: string; title: string }
/** One of the user's chats. It is read here and goes only to the server that keeps it anyway. */
function FromChat({ take }: { take(a: Asked): void }) {
  const [rows, setRows] = useState<ChatRow[] | null>(null), [failed, setFailed] = useState("")
  useEffect(() => {
    let gone = false
    http(url.chats.list()).then((r) => {
      const d = isObj(r.data) ? (r.data as { available?: boolean; chats?: ChatRow[] }) : {}, here = getChat()
      if (!gone) setRows(d.available !== false && d.chats?.length ? d.chats : here?.messages.length ? [{ id: "", title: "The chat of this browser" }] : [])
    }, () => { if (!gone) setRows([]) })
    return () => { gone = true }
  }, [])
  const pick = async (id: string) => {
    setFailed("")
    try {
      const messages = id === "here" ? getChat()?.messages : ((await http(url.chats.one(id))).data as { messages?: unknown[] } | null)?.messages
      if (!messages?.length) throw new Error("it is empty or gone")
      take(askedFrom(messages as Parameters<typeof askedFrom>[0]))
    } catch (e) { setFailed(`The chat was not read: ${errorText(e)}`) }
  }
  if (!rows?.length) return null
  return <><Select aria-label="Take it from a chat" className="min-w-0 flex-1 basis-44" value="" placeholder="Take it from a chat" onChange={(id) => void pick(id)} options={rows.map((r) => ({ value: r.id || "here", title: r.title || "Without a title" }))} />{failed ? <p role="alert" className="w-full text-sm text-err">{failed}</p> : null}</>
}

/* ---- tokens, and the original's ---- */

const SOME = 1500
function Tokens({ r }: { r: Rendered }) {
  const [most, setMost] = useState(SOME), list = r.tokens.slice(0, most)
  return (
    <>
      <ol aria-label="Tokens" className="flex flex-wrap gap-1 font-mono text-sm">
        {list.map((t, i) => <li key={i} className={cn("inline-flex max-w-full overflow-hidden rounded-xs border", t.special ? "border-fg-3" : "border-line")}><span className={cn("px-1 whitespace-pre-wrap [overflow-wrap:anywhere]", t.special ? "font-semibold" : "text-fg-2")}>{visible(t.text).replaceAll("↵\n", "↵")}</span><span className="num border-l border-line bg-raised px-1 text-xs leading-5 text-fg-3">{t.id}</span></li>)}
      </ol>
      {r.tokens.length > most ? <Button size="sm" className="mt-3" onClick={() => setMost(most * 4)}>Show more, {int(r.tokens.length - most)} are left</Button> : r.count > r.tokens.length ? <p className="mt-3 text-sm text-fg-3">The list ends here. {int(r.count - r.tokens.length)} more tokens follow.</p> : null}
      <p className="mt-3 text-sm text-pretty text-fg-3">A special token has a strong frame. A marker that falls into several tokens is only text to the model.</p>
    </>
  )
}
/** `body`: the request that gave `r`. */
function Against({ r, body, spaces }: { r: Rendered; body: string; spaces: boolean }) {
  const { source: _, ...rest } = JSON.parse(body) as Record<string, unknown>, theirs = useLatest(r.versus_original.same ? null : JSON.stringify({ id: ORIGINAL, ...rest }), async (q, signal) => (await api.chatTemplates.render(JSON.parse(q) as Record<string, unknown>, signal)) as Rendered, "")
  if (r.versus_original.same) return <Empty className="py-8" title="No difference here">For this conversation both give the same prompt, character for character. Try another sample, one with tools or with several turns.</Empty>
  if (theirs.error) return <ErrorNote>The original's prompt did not load: {errorText(theirs.error)}</ErrorNote>
  if (!theirs.value) return <Skeleton className="h-32" />
  const as = (s: string) => (spaces ? visible(s) : s)
  return <><p className="mb-2 text-sm text-fg-3">Lines with − are the original's, lines with + come from this template.</p><Diff from={as(theirs.value.prompt)} to={as(r.prompt)} label="Difference from the original's prompt" /></>
}
