// What is asked, and whom: the prompt, the kind, the aliases with their thinking, and how it is run.
import { useEffect, useLayoutEffect, useRef, useState, type FormEvent, type KeyboardEvent } from "react"
import { IconAdjustmentsHorizontal, IconPencil, IconPlayerPlayFilled, IconPlayerStopFilled, IconPlus, IconX } from "@tabler/icons-react"
import { cn } from "cn"

import { useEngine } from "@/app/engine"
import { Avatar } from "@/components/avatar"
import { Button } from "@/components/ui/button"
import { Field, Input, Textarea } from "@/components/ui/fields"
import { Segmented } from "@/components/ui/segmented"
import { baseOf, effortsOf, modelLooks, type Model } from "@/features/chat/store"
import { Pop } from "@/features/chat/send-while"
import { lookOf } from "@/lib/avatar"
import { aliasName } from "@/lib/format"
import { FEWEST, KINDS, levelName, MOST, NOTES, timesOf, TIMES, type Kind, type Run } from "./domain"
import { KIND_ICON } from "./choices"
import { compare, useCompare } from "./store"

const PLACEHOLDER: Record<Kind, string> = { text: "Ask all of them the same", html: "Describe a page to build", svg: "Describe a picture to draw" }

/** Over the results: one line that says what was asked, so that they have the room. A press on it brings the field back. */
export function Strip({ run, onOpen }: { run: Run; onOpen(): void }) {
  const busy = useCompare((s) => s.busy), models = useCompare((s) => s.models), looks = modelLooks(models ?? []), Icon = KIND_ICON[run.kind]
  return (
    <div className="arrive flex shrink-0 items-center gap-2 hud hud-solid pr-1.5">
      <button type="button" onClick={onOpen} aria-label={`Change the prompt: ${run.prompt}`} className="flex h-12 min-w-0 flex-1 items-center gap-2.5 pl-3.5 text-left hover:bg-hover">
        <Icon aria-hidden="true" className="size-4 shrink-0 text-fg-3" />
        <span className="min-w-0 flex-1 truncate text-lg">{run.prompt}</span>
        {run.hidden ? null : <span className="flex shrink-0 -space-x-1.5 pr-1 max-sm:hidden">{run.sides.slice(0, run.order.length).map((s, i) => <Avatar key={i} look={lookOf(looks, s.model)} size={22} />)}</span>}
        {timesOf(run) > 1 ? <span className="num shrink-0 pr-1 text-sm text-fg-3">{timesOf(run)}x</span> : null}
      </button>
      {busy ? <Button size="sm" onClick={() => compare.stop()}><IconPlayerStopFilled />Stop all</Button> : <Button size="sm" onClick={onOpen}><IconPencil />Change</Button>}
    </div>
  )
}

/** `small`: results stand below. `onRun`: a run began. */
export function Composer({ small, onRun }: { small: boolean; onRun(): void }) {
  const prompt = useCompare((s) => s.prompt), kind = useCompare((s) => s.kind), busy = useCompare((s) => !!s.busy), ready = useCompare((s) => s.picks.length >= FEWEST && !!s.models?.length), noModels = useCompare((s) => s.noModels)
  const box = useRef<HTMLTextAreaElement>(null)
  useLayoutEffect(() => {
    const el = box.current!
    el.style.height = "auto"
    el.style.height = `${el.scrollHeight}px`
  }, [prompt, small])
  useEffect(() => { if (matchMedia("(pointer: fine)").matches) box.current!.focus({ preventScroll: true }) }, [])
  const { frame } = useEngine(), model = frame?.engine.model ?? undefined
  const submit = (e?: FormEvent) => { e?.preventDefault(); if (compare.run(model)) onRun() }
  const keys = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key !== "Enter" || e.shiftKey || e.nativeEvent.isComposing || e.keyCode === 229) return
    e.preventDefault()
    submit()
  }
  return (
    <form onSubmit={submit} className="arrive hud hud-solid shrink-0 transition-colors has-[textarea:focus-visible]:border-ember">
      <textarea ref={box} aria-label="Prompt" rows={small ? 2 : 3} value={prompt} placeholder={PLACEHOLDER[kind]} onChange={(e) => compare.write(e.target.value)} onKeyDown={keys}
        className={cn("block w-full resize-none overflow-y-auto bg-transparent px-3.5 pt-3 pb-1.5 text-lg outline-none [overflow-wrap:anywhere] placeholder:text-fg-3", "max-h-[30dvh]")} />
      {kind === "text" ? null : <Note kind={kind} />}
      <div className="flex flex-wrap items-center gap-x-2 gap-y-2 px-2.5 pt-1 pb-2.5">
        <Segmented<Kind> label="Kind of output" value={kind} onChange={(k) => compare.choose({ kind: k })} options={KINDS} />
        <Picks />
        <div className="ml-auto flex items-center gap-1.5">
          <More />
          <Times />
          {busy ? <Button onClick={() => compare.stop()}><IconPlayerStopFilled />Stop all</Button>
            : <Button type="submit" variant="primary" disabled={!prompt.trim() || !ready}><IconPlayerPlayFilled />Run</Button>}
        </div>
      </div>
      {noModels ? <p role="alert" className="border-t border-line px-3.5 py-2 text-sm text-err">The list of aliases did not come: {noModels} <button type="button" className="font-medium underline underline-offset-3" onClick={() => void compare.open()}>Ask again</button></p> : null}
    </form>
  )
}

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
  const picks = useCompare((s) => s.picks), models = useCompare((s) => s.models), about = useCompare((s) => s.about), [open, setOpen] = useState(false)
  if (!models) return <span className="sweep h-9 w-64 rounded-md bg-raised" aria-hidden="true" />
  const looks = modelLooks(models), base = baseOf(models), of = (id: string) => models.find((m) => m.id === id)
  return (
    <ul aria-label="Aliases" className="flex min-w-0 flex-wrap items-center gap-1.5">
      {picks.map((p, i) => (
        <li key={i} className="flex h-9 min-w-0 items-center rounded-md border border-line-strong bg-surface pl-1.5">
          <Avatar look={lookOf(looks, p.model)} size={24} />
          <span className="max-w-44 truncate pl-2 font-medium" title={p.model}>{aliasName(p.model, base)}</span>
          <Level model={of(p.model)} value={p.effort} name={aliasName(p.model, base)} onChange={(effort) => compare.pick(i, { effort })} />
          {picks.length > FEWEST ? <button type="button" aria-label={`Take out ${aliasName(p.model, base)}`} onClick={() => compare.drop(i)} className="grid h-full w-7 place-items-center text-fg-3 hover:text-fg"><IconX className="size-3.5" /></button> : null}
        </li>
      ))}
      {picks.length < MOST && models.length ? (
        <li>
          <Pop open={open} onOpenChange={setOpen} className="max-h-96 w-80 overflow-y-auto p-1" trigger={<Button variant="ghost" className="px-2.5"><IconPlus />Add alias</Button>}>
            {models.map((m) => (
              <button key={m.id} type="button" onClick={() => { compare.add(m.id); setOpen(false) }} className="flex w-full items-start gap-2.5 rounded-md px-2 py-1.5 text-left hover:bg-raised">
                <Avatar look={lookOf(looks, m.id)} size={28} className="mt-0.5" />
                <span className="min-w-0 flex-1"><span className="block font-medium [overflow-wrap:anywhere]">{aliasName(m.id, base)}{picks.some((p) => p.model === m.id) ? <span className="font-normal text-fg-3">, once more</span> : null}</span>
                  {about[m.id] ? <span className="line-clamp-2 text-sm text-pretty text-fg-3">{about[m.id]}</span> : null}</span>
              </button>
            ))}
          </Pop>
        </li>
      ) : null}
    </ul>
  )
}

/** How much it thinks, on its chip. */
function Level({ model, value, name, onChange }: { model: Model | undefined; value: string; name: string; onChange(v: string): void }) {
  const [open, setOpen] = useState(false), levels = effortsOf(model, value)
  const choices = [{ value: "", title: "As the alias has it", about: model?.usual ? levelName(model.usual) : "" }, ...levels.map((v) => ({ value: v, title: levelName(v), about: "" }))]
  return (
    <Pop open={open} onOpenChange={setOpen} className="w-60 p-1"
      trigger={<button type="button" aria-label={`Thinking of ${name}: ${value ? levelName(value) : "as the alias has it"}`} className={cn("mx-1 h-6.5 rounded-sm px-1.5 text-sm whitespace-nowrap hover:bg-raised hover:text-fg", value ? "bg-raised text-fg" : "text-fg-3")}>{value ? levelName(value) : "Usual"}</button>}>
      <p className="px-2.5 pt-1.5 pb-1 text-sm text-fg-3">Thinking</p>
      <div role="radiogroup" aria-label={`Thinking of ${name}`}>
        {choices.map((c) => (
          <button key={c.value} type="button" role="radio" aria-checked={c.value === value} onClick={() => { onChange(c.value); setOpen(false) }} className={cn("flex min-h-8 w-full items-center gap-2 rounded-md px-2.5 text-left hover:bg-hover", c.value === value && "bg-raised font-medium")}>
            <span className="flex-1">{c.title}</span>{c.about ? <span className="text-sm font-normal text-fg-3">{c.about}</span> : null}
          </button>
        ))}
      </div>
    </Pop>
  )
}

function More() {
  const oneByOne = useCompare((s) => s.oneByOne), temperature = useCompare((s) => s.temperature), seed = useCompare((s) => s.seed), said = [oneByOne && "one by one", temperature !== null && `temperature ${temperature}`, seed !== null && `seed ${seed}`].filter(Boolean).join(", ")
  const num = (v: string, low: number, high: number) => (v.trim() && Number.isFinite(Number(v)) ? Math.min(high, Math.max(low, Number(v))) : null)
  return (
    <Pop className="grid w-84 gap-4 p-3.5" trigger={<Button variant="ghost" aria-label={`More${said ? `: ${said}` : ""}`} className={cn(said && "text-fg")}><IconAdjustmentsHorizontal /><span className="max-sm:hidden">{said ? said.charAt(0).toUpperCase() + said.slice(1) : "More"}</span></Button>}>
      <div>
        <p className="mb-1.5 text-sm font-medium text-fg-2">Order</p>
        <Segmented label="Order" value={oneByOne ? "one" : "all"} onChange={(v) => compare.choose({ oneByOne: v === "one" })} options={[{ value: "all", label: "All at once" }, { value: "one", label: "One after another" }]} />
        <p className="mt-1.5 text-sm text-pretty text-fg-3">Speeds are only fair one after another: side by side they share the engine.</p>
      </div>
      <div className="grid grid-cols-2 gap-3">
        <Field label="Temperature">{(c) => <Input {...c} key={temperature} type="number" min={0} max={2} step={0.1} placeholder="Usual" defaultValue={temperature ?? ""} className="num" onBlur={(e) => compare.choose({ temperature: num(e.target.value, 0, 2) })} />}</Field>
        <Field label="Seed">{(c) => <Input {...c} key={seed} type="number" step={1} placeholder="Random" defaultValue={seed ?? ""} className="num" onBlur={(e) => { const v = num(e.target.value, 0, Number.MAX_SAFE_INTEGER); compare.choose({ seed: v === null ? null : Math.round(v) }) }} />}</Field>
      </div>
      <p className="text-sm text-pretty text-fg-3">Each alias answers with its own instructions, adapters and settings. Its notes, tools and knowledge stay out, so a comparison never writes a note. With 2x or 3x and a seed, the second and third answers take the next seeds: with the same one they would be equal.</p>
    </Pop>
  )
}
