import { useEffect, useLayoutEffect, useRef, useState, type FormEvent, type KeyboardEvent, type MouseEvent } from "react"
import { IconAdjustmentsHorizontal, IconArrowUp, IconEngine, IconShieldCheck, IconShieldOff, IconShieldQuestion, IconCheck, IconChevronDown, IconPlayerStopFilled } from "@tabler/icons-react"
import { cn } from "cn"
import { Command } from "cmdk"

import { Avatar } from "@/components/avatar"
import { Button } from "@/components/ui/button"
import { Field, Input } from "@/components/ui/fields"
import { Select } from "@/components/ui/select"
import { Segmented } from "@/components/ui/segmented"
import { lookOf } from "@/lib/avatar"
import { aliasName } from "@/lib/format"
import { Tip } from "@/components/ui/tooltip"
import { ContextRing } from "./context-ring"
import { FIELD } from "./edit"
import { Attach, Files } from "./files"
import { Limits } from "./limits"
import { PERMITS, PERMIT_WORDS } from "./permit"
import { baseOf, effortFor, effortsOf, MODE_ABOUT, MODES, modelLooks } from "./store"
import { Pop, SendWhile } from "./send-while"
import { Stacks } from "./stacks"
import type { Mode, Waiting } from "./steer"
import { chat, useChat } from "./threads"

/** `bare`: inside the quick chat, which is its own frame. */
export function Composer({ bare = false }: { bare?: boolean }) {
  const [text, setText] = useState(chat().draft), busy = useChat((s) => s.busy)
  const work = useChat((s) => s.work), files = useChat((s) => s.files), reading = useChat((s) => s.reading), empty = !text.trim() && !files.some((f) => !f.edit)        // a file to edit says nothing without words
  const box = useRef<HTMLTextAreaElement>(null)
  // a question that was sent before all of the chat is here waits in the field
  const part = useChat((s) => s.before !== null), [due, setDue] = useState(false)
  // as high as its text, up to the class's limit; a scrollbar only past it, as some browsers draw one for a rounding
  const fit = () => {
    const el = box.current!
    el.style.overflowY = "hidden"
    el.style.height = "auto"
    el.style.height = `${el.scrollHeight}px`
    if (el.scrollHeight - el.clientHeight > 2) el.style.overflowY = "auto"
  }
  useLayoutEffect(fit, [text])
  useEffect(() => {   // another width breaks the lines anew
    let width = 0
    const seen = new ResizeObserver(([e]) => { if (e && e.contentRect.width !== width) { width = e.contentRect.width; fit() } })
    seen.observe(box.current!)
    return () => seen.disconnect()
  }, [])
  // the quick chat was just opened to type in; on a phone the page should not raise the keyboard by itself
  useEffect(() => { if (bare || matchMedia("(pointer: fine)").matches) box.current!.focus() }, [bare])
  const write = (v: string) => { chat().draft = v; setText(v) }
  const submit = (e?: FormEvent, mode: Mode = "next") => {
    e?.preventDefault()
    if (reading || empty || due) return
    if (part) {
      const mine = chat()
      setDue(true)
      return void mine.whole.then(() => {
        const said = box.current?.value          // none: the user went on to another chat, this one keeps the text as its draft
        setDue(false)
        if (said?.trim() || (said !== undefined && mine.get().files.length)) { write(""); void mine.send(said) }
      })
    }
    write("")
    void chat().say(text, mode)
  }
  /** A waiting message comes back; what is in the field stays, below it. */
  const edit = (w: Waiting) => {
    write([w.text, chat().draft].filter((t) => t.trim()).join("\n\n"))
    if (w.files) chat().addFiles(w.files)
    box.current?.focus()
  }
  const keys = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key !== "Enter" || e.nativeEvent.isComposing || e.keyCode === 229) return        // 229: Safari ends the composition before the key
    if (e.altKey) {
      e.preventDefault()
      const el = e.currentTarget
      el.setRangeText("\n", el.selectionStart, el.selectionEnd, "end")
      return write(el.value)
    }
    if (e.shiftKey && !busy) return
    e.preventDefault()
    submit(undefined, e.shiftKey ? "queue" : e.ctrlKey || e.metaKey ? "instant" : "next")
  }
  // the whole frame is the field: a press beside the buttons writes too (the pop-ups' presses arrive here as well, from outside the frame)
  const press = (e: MouseEvent<HTMLFormElement>) => {
    const at = e.target as Element
    if (e.button !== 0 || !e.currentTarget.contains(at) || at.closest("button, textarea")) return
    e.preventDefault()
    box.current!.focus()
  }
  return (
    <form onSubmit={submit} onMouseDown={press} className={cn("cursor-text", !bare && "hud hud-solid transition-colors has-[textarea:focus-visible]:border-ember")}>
      <Stacks onEdit={edit} className={cn("px-3.5 py-2.5", bare && "px-2 pt-0 pb-2")} />
      <Files files={files} reading={reading} onRemove={(i) => chat().detach(i)} className={cn("px-3.5 pt-3.5", bare && "px-2 pt-2")} />
      <textarea ref={box} {...{ [FIELD]: "" }} aria-label="Message" placeholder={busy ? "Send while it works" : work ? "Ask about the engine" : "Message the model"}
        onPaste={(e) => { const got = [...e.clipboardData.files]; if (got.length && !e.clipboardData.types.includes("text/plain")) { e.preventDefault(); void chat().attach(got) } }} rows={bare ? 1 : 2} value={text} onChange={(e) => write(e.target.value)}
        onKeyDown={keys}
        className={cn("block max-h-[30dvh] w-full resize-none overflow-hidden bg-transparent px-3.5 [overflow-wrap:anywhere] pt-3 pb-1.5 text-lg outline-none placeholder:text-fg-3", bare && "px-2 pt-1 text-base")} />
      <div className={cn("flex items-center gap-1 px-2 pb-2", bare && "px-0 pb-0")}>
        <Attach />
        <ModelPicker />
        <Settings short={bare} />
        <Work short={bare} />
        {work ? <Permission short={bare} /> : null}
        <div className="ml-auto flex shrink-0 items-center gap-1">
        <ContextRing />
        {busy
          ? <>
              <Button size="sm" aria-label="Stop" onClick={() => chat().stop()}><IconPlayerStopFilled /><span className={cn("max-sm:hidden", bare && "hidden")}>Stop</span></Button>
              <SendWhile variant="primary" label="Send next" off={empty || reading > 0} files={files.length > 0} note={`${empty || reading > 0 ? "Write a message first. " : ""}Alt Enter makes a new line.`} onSend={(mode) => submit(undefined, mode)}><IconArrowUp /></SendWhile>
            </>
          : <Button size="sm" type="submit" variant="primary" disabled={empty || reading > 0 || due} aria-label="Send"><IconArrowUp /><span className={cn(!due && "max-sm:hidden")}>{due ? "Loading the chat…" : "Send"}</span></Button>}
        </div>
      </div>
    </form>
  )
}

/** The model list, searchable; aliases go by their short name. */
function ModelPicker() {
  const model = useChat((s) => s.model), models = useChat((s) => s.models), busy = useChat((s) => s.busy), looks = modelLooks(models)
  const [open, setOpen] = useState(false)
  useEffect(() => { void chat().loadModels() }, [])
  const base = baseOf(models)
  const name = model ? aliasName(model, base) : "Engine's model"
  return (
    <Pop open={open} onOpenChange={(o) => { setOpen(o); if (o) void chat().loadModels() }} className="w-72"
      trigger={<Button size="sm" variant="ghost" aria-label={`Model: ${name}`} className="min-w-0 shrink pl-1.5"><Avatar look={lookOf(looks, model)} size={22} live busy={busy} /><span className="truncate">{name}</span><IconChevronDown className="max-sm:hidden" /></Button>}>
      <Command label="Choose a model">
        <Command.Input autoFocus placeholder="Search models" className="h-10 w-full border-b border-line bg-transparent px-3 text-base outline-none placeholder:text-fg-3" />
        <Command.List className="max-h-64 overflow-y-auto p-1">
          <Command.Empty className="px-3 py-4 text-center text-sm text-fg-3">{models.length ? "No model matches." : "The engine listed no models."}</Command.Empty>
          {models.map((m) => (
            <Command.Item key={m.id} value={m.id} keywords={[aliasName(m.id, base)]} onSelect={() => { chat().setModel(m.id); setOpen(false) }}
              className="flex min-h-8 cursor-pointer items-center gap-2 rounded-md px-2.5 py-1 text-base data-[selected=true]:bg-raised">
              <Avatar look={lookOf(looks, m.id)} size={24} />
              <span className="min-w-0 flex-1 [overflow-wrap:anywhere]">{aliasName(m.id, base)}</span>
              {m.id === model ? <><IconCheck aria-hidden="true" className="size-4" /><span className="sr-only">Selected</span></> : null}
            </Command.Item>
          ))}
        </Command.List>
      </Command>
    </Pop>
  )
}

const cap = (s: string) => (s === "xhigh" ? "XHigh" : s.charAt(0).toUpperCase() + s.slice(1))

/** Whether the engine's tools go with the questions. */
function Work({ short }: { short: boolean }) {
  const work = useChat((s) => s.work), busy = useChat((s) => s.busy), begun = useChat((s) => s.messages.length > 0)
  return (
    <Tip label={`${work ? "Engine work is on: the model can read this engine and change it with your yes." : "Engine work is off: a plain chat. The model keeps the tools, skills and notes of its alias, but cannot read or change this engine."}${begun ? "\nChanging it makes the engine read this chat again." : ""}`}>
      <Button size="sm" variant="ghost" aria-label="Engine work" aria-pressed={work} disabled={busy} onClick={() => chat().setWork(!work)} className={cn(work ? "bg-raised text-fg" : "text-fg-3", busy && "max-sm:hidden")}>
        <IconEngine /><span className={cn("max-md:hidden", short && "hidden")}>Engine work</span>
      </Button>
    </Tip>
  )
}

const SHIELD = { ask: IconShieldQuestion, auto: IconShieldCheck, full: IconShieldOff }

/** Who says yes to the agent's changes, always in sight: with Full on, nothing asks any more. */
function Permission({ short }: { short: boolean }) {
  const permit = useChat((s) => s.permit), [open, setOpen] = useState(false)
  const Icon = SHIELD[permit]
  return (
    <Pop open={open} onOpenChange={setOpen} className="w-80 p-1"
      trigger={<Button size="sm" variant="ghost" aria-label={`Changes: ${cap(permit)}`} className={cn(permit === "full" && "text-warn hover:text-warn")}><Icon /><span className={cn("max-sm:hidden", short && "hidden")}>{cap(permit)}</span></Button>}>
      <div role="radiogroup" aria-label="Changes the assistant makes">
        {PERMITS.map((p) => {
          const Each = SHIELD[p]
          return (
            <button key={p} type="button" role="radio" aria-checked={p === permit} onClick={() => { chat().setPermit(p); setOpen(false) }}
              className="flex w-full items-start gap-2.5 rounded-md px-2.5 py-2 text-left hover:bg-raised">
              <Each aria-hidden="true" className={cn("mt-0.5 size-4 shrink-0 text-fg-3", p === "full" && "text-warn")} />
              <span className="min-w-0 flex-1"><span className="block text-base font-medium">{cap(p)}</span><span className="block text-sm text-pretty text-fg-3">{PERMIT_WORDS[p]}</span></span>
              {p === permit ? <IconCheck aria-hidden="true" className="mt-0.5 size-4 shrink-0" /> : null}
            </button>
          )
        })}
      </div>
    </Pop>
  )
}

function Settings({ short }: { short: boolean }) {
  const chosen = useChat((s) => s.effort), mode = useChat((s) => s.mode), temp = useChat((s) => s.temp)
  const model = useChat((s) => s.models.find((m) => m.id === s.model)), effort = effortFor(model, chosen), efforts = effortsOf(model, chosen)
  const commit = (v: string) => chat().setTemp(v.trim() ? Number(v) : NaN)
  return (
    <Pop className="grid w-88 gap-4 p-3.5"
      trigger={<Button size="sm" variant="ghost" aria-label={`Thinking effort ${effort}, ${mode ? `${mode} mode, ` : ""}temperature ${temp}`}><IconAdjustmentsHorizontal className="max-sm:hidden" /><span>{effort === "none" ? "No thinking" : <>{cap(effort)}<span className={cn("max-sm:hidden", short && "hidden")}> thinking</span></>}</span>{mode ? `, ${mode}` : ""}</Button>}>
      <div>
        <p className="mb-1.5 text-sm font-medium text-fg-2">Thinking effort</p>
        <Segmented label="Thinking effort" value={effort} onChange={chat().setEffort} options={efforts.map((value) => ({ value, label: cap(value) }))} />
      </div>
      <Field label="Quality mode" hint="What each mode does is on the Engine page.">
        {(control) => (
          <Select {...control} className="w-full" value={mode} onChange={chat().setMode} options={[
              { value: "", title: "Not set here", about: "As the alias or the engine is set." }, ...MODES.map((m) => ({ value: m, title: cap(m), about: MODE_ABOUT[m] }))]} />
        )}
      </Field>
      <Field label="Temperature" hint="Lower is more predictable, higher more varied.">
        {(control) => (
          <div className="flex items-center gap-3">
            <input type="range" aria-label="Temperature slider" min={0} max={2} step={0.1} value={temp} onChange={(e) => commit(e.target.value)} className="min-w-0 flex-1 accent-(--fg)" />
            <Input {...control} key={temp} type="number" min={0} max={2} step={0.1} defaultValue={temp} className="num w-18"
              onBlur={(e) => commit(e.target.value)} onKeyDown={(e) => { if (e.key === "Enter") commit(e.currentTarget.value) }} />
          </div>
        )}
      </Field>
      <Limits />
    </Pop>
  )
}
