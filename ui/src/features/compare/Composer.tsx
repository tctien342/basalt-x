// What is asked, and whom: the prompt, the kind, the aliases with their thinking, and how it is run.
import { useEffect, useLayoutEffect, useRef, useState, type FormEvent, type KeyboardEvent } from "react"
import { IconAdjustmentsHorizontal, IconCopyPlus, IconPaperclip, IconPlayerPauseFilled, IconPlayerPlayFilled, IconPlayerStopFilled, IconPlaylistAdd, IconPlus, IconReload, IconTags, IconX } from "@tabler/icons-react"
import { HoverCard } from "radix-ui"
import { cn } from "cn"

import { Avatar } from "@/components/avatar"
import { Comes } from "@/components/motion/comes"
import { Button } from "@/components/ui/button"
import { tried } from "@/components/ui/failure"
import { Input, Textarea } from "@/components/ui/fields"
import { Segmented } from "@/components/ui/segmented"
import { Sideways } from "@/components/ui/sideways"
import { toast } from "@/components/ui/toast"
import { baseOf, type Model, modelLooks } from "@/features/chat/store"
import { Attach, DropHere, Files } from "@/features/chat/files"
import { Pop } from "@/features/chat/send-while"
import type { Attachment } from "@/features/chat/attach"
import { lookOf, looksWith } from "@/lib/avatar"
import { aliasName } from "@/lib/format"
import { AddAlias } from "./AddAlias"
import { Grip, useArrange } from "./arrange"
import { FEWEST, KINDS, isOpen, levelName, MOST, NOTES, RETRIES, TIMES, type Kind, type Run } from "./domain"
import { AliasList, KIND_ICON, Levels } from "./choices"
import { Holds } from "./Setting"
import { compare, FILES_MOST, useCompare } from "./store"
import type { Order } from "./wire"

const PLACEHOLDER: Record<Kind, string> = { text: "Ask all of them the same", html: "Describe a page to build", svg: "Describe a picture to draw" }

/** Over the results: one line that says what was asked, so that they have the room, and what can be done: one alias more here, or another comparison like it. A press on the prompt is "Edit as new". */
export function Strip({ run, onOpen, onRepeat }: { run: Run; onOpen(): void; onRepeat(): void }) {
  const looks = looksWith(modelLooks(useCompare((s) => s.models) ?? []), run.columns.map((c) => c.model)), Icon = KIND_ICON[run.kind], open = isOpen(run.state), held = run.state === "paused" && run.why === "hand"
  return (
    <div className="arrive flex shrink-0 items-center gap-1.5 hud hud-solid pr-1.5">
      <button type="button" onClick={onOpen} aria-label={`Edit as new: ${run.prompt}`} title="Edit as new" className="flex h-12 min-w-0 flex-1 items-center gap-2.5 pl-3.5 text-left hover:bg-hover">
        <Icon aria-hidden="true" className="size-4 shrink-0 text-fg-3" />
        <span className="min-w-0 flex-1 truncate text-lg">{run.prompt}</span>
        {run.hidden ? null : <span className="flex shrink-0 -space-x-1.5 pr-1 max-sm:hidden">{run.order.map((i) => run.columns[i]).map((c, i) => <Avatar key={i} look={c.avatar || lookOf(looks, c.model)} size={22} />)}</span>}
        {run.times > 1 ? <span className="num shrink-0 pr-1 text-sm text-fg-3">{run.times}x</span> : null}
      </button>
      {run.keywords ? <Keywords all={run.keywords} /> : null}
      {run.files.length ? <With run={run} /> : null}
      <AddAlias run={run} trigger={<Button size="sm" variant="primary"><IconPlus />Add alias</Button>} />
      {open ? (
        <>
          {run.state === "queued" ? null : <Button size="sm" title={held ? undefined : "The queue stands still too"} onClick={() => tried(compare.act(run.id, held ? "resume" : "pause"))}>{held ? <><IconPlayerPlayFilled />Resume</> : <><IconPlayerPauseFilled /><span className="max-sm:sr-only">Pause</span></>}</Button>}
          <Button size="sm" onClick={() => tried(compare.act(run.id, "stop"))}><IconPlayerStopFilled /><span className="max-sm:sr-only">{run.state === "queued" ? "Take out" : "Stop all"}</span></Button>
        </>
      ) : (
        <>
          <Button size="sm" variant="ghost" title="Opens the form with all of this, for a new comparison" onClick={onOpen}><IconCopyPlus /><span className="max-sm:sr-only">Edit as new</span></Button>
          <Button size="sm" variant="ghost" title="All aliases once more, as a new comparison" onClick={onRepeat}><IconReload /><span className="max-sm:sr-only">Run again</span></Button>
        </>
      )}
    </div>
  )
}
/** What the engine put behind the prompt: under the pointer, or pressed. */
function Keywords({ all }: { all: string[][] }) {
  const [open, setOpen] = useState(false)
  return (
    <HoverCard.Root open={open} onOpenChange={setOpen} openDelay={120} closeDelay={220}>
      <HoverCard.Trigger asChild><Button size="sm" variant="ghost" aria-label="Test keywords" aria-haspopup="dialog" aria-expanded={open} className="px-2" onClick={() => setOpen(true)}><IconTags /></Button></HoverCard.Trigger>
      <HoverCard.Portal>
        <HoverCard.Content role="dialog" aria-label="Test keywords" side="bottom" align="end" sideOffset={8} collisionPadding={8} className="z-50 w-88 max-w-[calc(100vw-1rem)] origin-(--radix-hover-card-content-transform-origin) hud hud-solid p-4 shadow-float">
          <Comes kind="menu" />
          <h3 className="font-semibold">Test keywords</h3>
          <dl className="mt-2 grid gap-2.5 text-sm">{all.map((words, r) => <div key={r}>{all.length > 1 ? <dt className="text-fg-3">Answer {r + 1}</dt> : null}<dd className="text-pretty text-fg">{words.join(", ")}</dd></div>)}</dl>
          <p className="mt-3 border-t border-line pt-3 text-sm text-pretty text-fg-3">The engine found them from your prompt and put them at its end. {all.length > 1 ? "Every alias gets the same five for the same answer, and each answer has its own, so that none comes out twice, at temperature 0 too." : "Every alias gets the same five. Another run gets others."}</p>
        </HoverCard.Content>
      </HoverCard.Portal>
    </HoverCard.Root>
  )
}
/** The files that went with the prompt; read when one asks for them. */
function With({ run }: { run: Run }) {
  const [files, setFiles] = useState<Attachment[] | null>(null), [open, setOpen] = useState(false), n = run.files.length
  const show = (o: boolean) => { setOpen(o); if (o && !files) tried(compare.filesOf(run).then(setFiles)) }
  return <Pop open={open} onOpenChange={show} className="w-84 p-3.5" trigger={<Button size="sm" variant="ghost"><IconPaperclip /><span className="num">{n}</span><span className="max-sm:sr-only">{n === 1 ? "file" : "files"}</span></Button>}><Files files={files ?? []} reading={files ? 0 : n} className="[&_img]:max-h-40" /></Pop>
}

/** `from`: its results stand below, and the form was filled from it. `onRun`: one was started, with its id. `onSetting`: what all comparisons do beside other requests is to be changed. */
export function Composer({ from, onRun, onSetting, onClose }: { from: Run | null; onRun(id: string): void; onSetting(): void; onClose(): void }) {
  const small = !!from
  const alone = useCompare((s) => s.way === "measured")
  const prompt = useCompare((s) => s.prompt), kind = useCompare((s) => s.kind), files = useCompare((s) => s.files), reading = useCompare((s) => s.reading), starting = useCompare((s) => s.starting), queued = useCompare((s) => !!s.queue && (!!s.queue.running || !!s.queue.waiting.length)), noModels = useCompare((s) => s.noModels)
  const ready = useCompare((s) => s.picks.length >= FEWEST && !!s.models?.length && !!s.prompt.trim() && !s.reading && !s.starting)
  const box = useRef<HTMLTextAreaElement>(null)
  useLayoutEffect(() => {
    const el = box.current!
    el.style.height = "auto"
    el.style.height = `${el.scrollHeight}px`
  }, [prompt, small])
  useEffect(() => { if (matchMedia("(pointer: fine)").matches) box.current!.focus({ preventScroll: true }) }, [])
  const submit = (e?: FormEvent) => { e?.preventDefault(); if (ready) tried(compare.start().then((id) => { if (id) onRun(id) })) }
  const enqueue = () => tried(compare.enqueue().then((place) => { if (place !== null) toast(place ? `Added to the queue, place ${place}` : "It runs now") }))
  const keys = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key !== "Enter" || e.shiftKey || e.nativeEvent.isComposing || e.keyCode === 229) return
    e.preventDefault()
    submit()
  }
  return (
    <form onSubmit={submit} className="arrive relative hud hud-solid shrink-0 transition-colors has-[textarea:focus-visible]:border-ember">
      {from ? <AsNew from={from} onClose={onClose} /> : null}
      <textarea ref={box} aria-label="Prompt" rows={small ? 2 : 3} value={prompt} placeholder={PLACEHOLDER[kind]} onChange={(e) => compare.write(e.target.value)} onKeyDown={keys}
        onPaste={(e) => { const got = [...e.clipboardData.files]; if (got.length && !e.clipboardData.types.includes("text/plain")) { e.preventDefault(); void compare.attach(got) } }}
        className={cn("block w-full resize-none overflow-y-auto bg-transparent px-3.5 pt-3 pb-1.5 text-lg outline-none [overflow-wrap:anywhere] placeholder:text-fg-3", "max-h-[30dvh]")} />
      <Files files={files} reading={reading} onRemove={(i) => compare.detach(i)} className="px-3.5 pt-2.5 pb-2" />
      {kind === "text" ? null : <Note kind={kind} />}
      <div className="flex flex-wrap items-center gap-x-2 gap-y-2 px-2.5 pt-1 pb-2.5">
        <Segmented<Kind> label="Kind of output" value={kind} onChange={(k) => compare.choose({ kind: k })} options={KINDS} />
        <Picks />
        <div className="ml-auto flex flex-wrap items-center justify-end gap-1.5">
          {files.length < FILES_MOST ? <Attach take={take} /> : null}
          <More />
          <Times />
          {queued ? <Button disabled={!ready} onClick={enqueue}><IconPlaylistAdd />Add to queue</Button> : null}
          <Button type="submit" variant="primary" disabled={!ready} aria-busy={starting}><IconPlayerPlayFilled />{from ? "Run as new" : "Run"}</Button>
        </div>
      </div>
      {alone ? null : <Holds onChange={onSetting} className="px-3.5 pb-2.5" />}
      {noModels ? <p role="alert" className="border-t border-line px-3.5 py-2 text-sm text-err">The list of aliases did not come: {noModels} <button type="button" className="font-medium underline underline-offset-3" onClick={() => void compare.open()}>Ask again</button></p> : null}
      <DropHere take={take} />
    </form>
  )
}

/** What the form does while the results of another one stand under it, and the other way when that is what was meant. */
function AsNew({ from, onClose }: { from: Run; onClose(): void }) {
  const more = useCompare(() => compare.extra(from).length), [busy, setBusy] = useState(false)
  const add = () => { setBusy(true); tried(compare.extend(compare.extra(from)).then(onClose).finally(() => setBusy(false))) }
  return (
    <div className="flex flex-wrap items-center gap-x-3 gap-y-1 border-b border-line py-1.5 pr-1.5 pl-3.5 text-sm text-fg-2">
      <p className="min-w-0 max-sm:basis-full">This makes a new comparison. The one you came from stays.</p>
      {more ? <Button size="sm" disabled={busy} onClick={add}><IconPlus />{more === 1 ? "Only add the new alias to that one" : `Only add the ${more} new aliases to that one`}</Button> : null}
      <Button size="sm" variant="ghost" className="ml-auto" onClick={onClose}>Cancel</Button>
    </div>
  )
}

const take = (files: File[]) => void compare.attach(files)

/** More than one answer shows whether a good one was luck. */
function Times() {
  const times = useCompare((s) => s.times)
  return <Segmented<string> label="Answers of each alias" value={String(times)} onChange={(v) => compare.choose({ times: Number(v) })} options={TIMES.map((n) => ({ value: String(n), label: `${n}x` }))} />
}

/** What goes behind the prompt of a page or a drawing, open to see and to change. */
function Note({ kind }: { kind: Kind }) {
  const notes = useCompare((s) => s.notes), [edit, setEdit] = useState(false), text = notes[kind] ?? NOTES[kind], own = text !== NOTES[kind]
  const put = (v: string | undefined) => { const { [kind]: _, ...rest } = notes; compare.choose({ notes: v === undefined || v === NOTES[kind] ? rest : { ...rest, [kind]: v } }) }
  if (!edit) {
    return (
      <p className="flex items-baseline gap-2 px-3.5 pb-1 text-sm text-fg-3">
        <span className="min-w-0 max-md:line-clamp-1" title={text}><span className="text-fg-2">Goes with it:</span> {text.trim() || "nothing"}</span>
        <button type="button" className="shrink-0 font-medium text-fg-2 underline underline-offset-3 hover:text-fg" onClick={() => setEdit(true)}>Change</button>
      </p>
    )
  }
  return (
    <div className="px-3.5 pb-1.5">
      <Textarea aria-label="Goes with the prompt" autoFocus value={text} onChange={(e) => put(e.target.value)} className="min-h-16 text-sm" />
      <div className="mt-1.5 flex gap-1.5"><Button size="sm" onClick={() => setEdit(false)}>Done</Button>{own ? <Button size="sm" variant="ghost" onClick={() => put(undefined)}>Back to the usual text</Button> : null}</div>
    </div>
  )
}

function Picks() {
  const picks = useCompare((s) => s.picks), models = useCompare((s) => s.models), [open, setOpen] = useState(false), [added, setAdded] = useState(-1)
  // each chip has a number of its own, as the same alias may be there twice
  const [ids, setIds] = useState<readonly number[]>(() => picks.map((_, i) => i)), box = useRef<HTMLUListElement>(null)
  if (ids.length !== picks.length) setIds(Array.from(picks, (_, i) => ids[i] ?? Math.max(-1, ...ids) + 1 + i - ids.length))
  const line = useArrange(box, ids, (next) => { compare.line(next.map((id) => ids.indexOf(id))); setIds(next) })
  if (!models) return <span className="sweep h-9 w-64 rounded-md bg-raised" aria-hidden="true" />
  const looks = modelLooks(models), base = baseOf(models), of = (id: string) => models.find((m) => m.id === id)
  return (
    // on a phone the aliases are one line; what adds another stays beside it
    <div className="flex min-w-0 items-center gap-1.5 max-md:w-full">
      <Sideways at={`${added} ${picks.length}`} row="md:w-full">
        <ul ref={box} {...line.hold} aria-label="Aliases" className="flex items-center gap-1.5 md:flex-wrap">
          {line.laid.map((id) => ({ id, i: ids.indexOf(id) })).filter(({ i }) => picks[i]).map(({ id, i }) => { const p = picks[i]; return (
            <li key={id} data-item={id} data-handle="" data-on={i === added ? "" : undefined} style={{ order: line.at(id) }} className="flex h-9 min-w-0 cursor-grab items-center rounded-md border border-line-strong bg-surface pl-2 select-none active:cursor-grabbing data-[held]:z-10 data-[held]:shadow-float">
              <Grip name={aliasName(p.model, base)} className="mr-0.5" />
              <Avatar look={lookOf(looks, p.model)} size={24} />
              <span className="max-w-44 truncate pl-2 font-medium" title={p.model}>{aliasName(p.model, base)}</span>
              <Level model={of(p.model)} value={p.effort} name={aliasName(p.model, base)} onChange={(effort) => compare.pick(i, { effort })} />
              {picks.length > FEWEST ? <button type="button" aria-label={`Take out ${aliasName(p.model, base)}`} onClick={() => { setAdded(-1); setIds(ids.toSpliced(i, 1)); compare.drop(i) }} className="grid h-full w-7 place-items-center text-fg-3 hover:text-fg"><IconX className="size-3.5" /></button> : null}
            </li>
          ) })}
        </ul>
        {line.said}
      </Sideways>
      {picks.length < MOST && models.length ? (
        <Pop open={open} onOpenChange={setOpen} className="max-h-96 w-80 overflow-y-auto p-1" trigger={<Button variant="ghost" className="shrink-0 px-2.5" aria-label="Add alias"><IconPlus /><span className="max-md:hidden">Add alias</span></Button>}>
          <AliasList there={picks.map((p) => p.model)} onPick={(id) => { setAdded(picks.length); compare.add(id); setOpen(false) }} />
        </Pop>
      ) : null}
    </div>
  )
}

/** How much it thinks, on its chip. */
function Level({ model, value, name, onChange }: { model: Model | undefined; value: string; name: string; onChange(v: string): void }) {
  const [open, setOpen] = useState(false)
  return (
    <Pop open={open} onOpenChange={setOpen} className="w-60 p-1"
      trigger={<button type="button" aria-label={`Thinking of ${name}: ${value ? levelName(value) : "as the alias has it"}`} className={cn("mx-1 h-6.5 rounded-sm px-1.5 text-sm whitespace-nowrap hover:bg-raised hover:text-fg", value ? "bg-raised text-fg" : "text-fg-3")}>{value ? levelName(value) : "Usual"}</button>}>
      <Levels model={model} value={value} name={name} onChange={(v) => { onChange(v); setOpen(false) }} />
    </Pop>
  )
}

/** Where an own temperature begins. */
const FIRST_OWN = 0.7
function More() {
  const kind = useCompare((s) => s.kind), retries = useCompare((s) => s.retries), way = useCompare((s) => s.way), temperature = useCompare((s) => s.temperature), said = [kind !== "text" && (retries ? `up to ${retries} ${retries === 1 ? "retry" : "retries"}` : "no retries"), way === "one" && "one by one", way === "measured" && "measures speed", temperature !== null && `temperature ${temperature}`].filter(Boolean).join(", ")
  const warmth = temperature === null ? "alias" : temperature === 0 ? "zero" : "own"
  const num = (v: string, low: number, high: number) => (v.trim() && Number.isFinite(Number(v)) ? Math.min(high, Math.max(low, Number(v))) : null)
  return (
    <Pop className="grid max-h-[var(--radix-popover-content-available-height)] w-84 gap-4 overflow-y-auto overscroll-contain p-3.5" trigger={<Button variant="ghost" aria-label={`More${said ? `: ${said}` : ""}`} className={cn(said && "text-fg")}><IconAdjustmentsHorizontal /><span className="max-sm:hidden">{said ? said.charAt(0).toUpperCase() + said.slice(1) : "More"}</span></Button>}>
      <div>
        <p className="mb-1.5 text-sm font-medium text-fg-2">Temperature</p>
        <div className="flex items-center gap-2">
          <Segmented label="Temperature" value={warmth} onChange={(v) => compare.choose({ temperature: v === "alias" ? null : v === "zero" ? 0 : FIRST_OWN })} options={[{ value: "alias", label: "As each alias has it" }, { value: "zero", label: "0" }, { value: "own", label: "Own" }]} />
          {warmth === "own" ? <Input key={temperature} aria-label="Own temperature" type="number" min={0} max={2} step={0.1} defaultValue={temperature ?? ""} className="num h-8 min-w-0 flex-1 px-2" onBlur={(e) => compare.choose({ temperature: num(e.target.value, 0, 2) })} /> : null}
        </div>
        <p className="mt-1.5 text-sm text-pretty text-fg-3">{warmth === "own" ? "The same for every alias, from 0 to 2. Higher: more varied words." : "0: the likeliest word each time. For fair tests of facts and code; long answers can still differ from run to run."}</p>
      </div>
      <div>
        <p className="mb-1.5 text-sm font-medium text-fg-2">Order</p>
        <Segmented<Order> label="Order" value={way} onChange={(v) => compare.choose({ way: v })} options={[{ value: "all", label: "All at once" }, { value: "one", label: "One by one" }, { value: "measured", label: "Measure speed" }]} />
        <p className="mt-1.5 text-sm text-pretty text-fg-3">{way === "measured" ? "One answer at a time, alias by alias, only while the engine does nothing else. Takes longest." : "One by one leaves more of the engine to others. Neither says anything of speed."}</p>
      </div>
      {kind === "text" ? null : (
        <div>
          <p className="mb-1.5 text-sm font-medium text-fg-2">Retries for a faulty {kind === "html" ? "page" : "drawing"}</p>
          <Segmented<string> label="Retries" value={String(retries)} onChange={(v) => compare.choose({ retries: Number(v) })} options={RETRIES.map((n) => ({ value: String(n), label: String(n) }))} />
          <p className="mt-1.5 text-sm text-pretty text-fg-3">{retries ? "Each answer is checked for errors. A faulty one goes back to its alias with what is wrong, so many times at most." : "Each answer is checked for errors, and stays as it is."}</p>
        </div>
      )}
      <p className="text-sm text-pretty text-fg-3">Before it starts, the engine finds five keywords about your prompt for each answer and puts them at its end. Every alias gets the same five; the next answers of 2x and 3x get others, so they differ at temperature 0 too.</p>
      <p className="text-sm text-pretty text-fg-3">Each alias answers with its own instructions, adapters and settings. Its notes, tools and knowledge stay out, so a comparison never writes a note.</p>
    </Pop>
  )
}
