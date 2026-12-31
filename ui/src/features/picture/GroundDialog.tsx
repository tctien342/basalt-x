// One background that a model writes: first the wish, then the picture beside its code, changes by words or by hand, and its versions.
import { useEffect, useRef, useState, useSyncExternalStore } from "react"
import { IconArrowBackUp, IconDeviceFloppy, IconPlayerStopFilled, IconReload, IconSparkles, IconTool, IconTrash } from "@tabler/icons-react"
import { cn } from "cn"

import { Button } from "@/components/ui/button"
import { tried } from "@/components/ui/failure"
import { Field, Input, Textarea } from "@/components/ui/fields"
import { Confirm, Modal } from "@/components/ui/overlay"
import { Select } from "@/components/ui/select"
import { baseOf } from "@/features/chat/store"
import { CodeEditor } from "@/features/script/CodeEditor"
import { int } from "@/lib/format"
import { demo, type Fault } from "./ground"
import { moves, own, saidOf, type Version, type Whole } from "./own"
import { paintCode, Unpainted } from "./run"
import { sampled } from "./tiles"
import { useWriters, WrittenBy } from "./WrittenBy"

/** `id`: "" for a new one. `onUse`: with the id of it in the list. */
export default function GroundDialog({ id, onId, onUse, onClose }: { id: string; onId(id: string): void; onUse(id: string): void; onClose(): void }) {
  const whole = useSyncExternalStore(own.subscribe, () => own.get().wholes[id])
  useEffect(() => { own.open(id); return () => own.open("") }, [id])
  if (!id) return <New onId={onId} onClose={onClose} />
  return whole ? <One key={whole.id} whole={whole} onUse={() => onUse(`own.${whole.id}`)} onClose={onClose} /> : <Modal open onOpenChange={onClose} title="Background" size="full" tall><p role="status" className="p-6 text-center text-fg-3">It is read</p></Modal>
}

function New({ onId, onClose }: { onId(id: string): void; onClose(): void }) {
  const [prompt, setPrompt] = useState(""), [name, setName] = useState(""), [alias, setAlias] = useState<string | null>(null), [tries, setTries] = useState<number>(), [busy, setBusy] = useState(false)
  const write = () => { setBusy(true); tried(own.write(prompt.trim(), alias, name.trim(), tries).then((w) => onId(w.id)).finally(() => setBusy(false))) }
  return (
    <Modal open onOpenChange={onClose} title="New background" description="A model writes a small program that draws it. The program runs shut in: without the page and without the network." size="medium"
      footer={<><Button onClick={onClose}>Cancel</Button><Button variant="primary" disabled={busy || !prompt.trim()} onClick={write}><IconSparkles />Write it</Button></>}>
      <div className="flex flex-col gap-4">
        <Field label="What it shows">{(c) => <Textarea {...c} autoFocus rows={4} maxLength={4000} value={prompt} placeholder="A harbour at dusk: a pier, boats and lights on the water" onChange={(e) => setPrompt(e.target.value)} onKeyDown={(e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey) && prompt.trim() && !busy) write() }} />}</Field>
        <Field label="Name" hint="Left empty, the model gives it one.">{(c) => <Input {...c} value={name} maxLength={60} onChange={(e) => setName(e.target.value)} />}</Field>
        <By mine={alias} tries={tries} onChange={(c) => { if (c.alias !== undefined) setAlias(c.alias); if (c.tries !== undefined) setTries(c.tries) }} />
      </div>
    </Modal>
  )
}

const TRIES = Array.from({ length: 11 }, (_, n) => ({ value: String(n), title: n === 1 ? "once" : n ? `${n} times` : "never" }))
/** Who writes this one and how often a fault is mended, and the way to take both for all. `mine` null: it goes with the choice for all. */
function By({ mine, tries, row, onChange, disabled }: { mine: string | null; tries?: number; row?: Whole; onChange(c: { alias?: string | null; tries?: number }): void; disabled?: boolean }) {
  const all = useSyncExternalStore(own.subscribe, () => own.get().setting), base = baseOf(useWriters())
  if (!all) return null
  const often = tries ?? all.tries, differs = (mine !== null && mine !== all.alias) || often !== all.tries
  return (
    <div className="flex min-w-0 flex-1 flex-col gap-2">
      <WrittenBy value={mine ?? all.alias} writer={row?.writer ?? mine ?? all.writer} gone={row ? row.missing : mine === null && all.gone ? all.alias : null} disabled={disabled} onChange={(a, id) => onChange({ alias: a === all.alias ? null : id })} />
      <div className="flex flex-wrap items-center gap-2 text-sm">
        <span className="text-fg-3">A fault is mended</span>
        <Select aria-label="How often a fault is mended" value={String(often)} options={TRIES} disabled={disabled} onChange={(v) => onChange({ tries: Number(v) })} className="h-8 text-sm" />
        {differs ? <Button size="sm" variant="ghost" disabled={disabled} onClick={() => tried(own.setAll({ ...(mine === null ? {} : { alias: mine === base ? null : mine }), tries: often }).then(() => { if (mine !== null) onChange({ alias: null }) }))}>Use for all</Button> : <span className="text-fg-3">Used for all</span>}
      </div>
    </div>
  )
}

/** Faults that leave nothing to see. */
const NOTHING = /^(?:script|time|empty|none|cut)$/
const BY = { model: "", hand: "By hand", back: "" } as const
const about = (v: Version): string => BY[v.by] || v.asked || "Written"
function One({ whole: w, onUse, onClose }: { whole: Whole; onUse(): void; onClose(): void }) {
  const busy = moves(w), [draft, setDraft] = useState<{ of: number | null; code: string } | null>(null), [name, setName] = useState<string | null>(null), [wish, setWish] = useState(""), [old, setOld] = useState<{ number: number; code: string } | null>(null)
  const [sure, setSure] = useState<"" | "delete" | "close">(""), [acting, setActing] = useState(false)
  // what was typed belongs to the version it was typed into
  const typed = draft && draft.of === w.version ? draft.code : null, code = old?.code ?? typed ?? w.code ?? "", changed = typed !== null && typed !== w.code, named = name !== null && name.trim() !== w.name, picture = usePicture(code)
  const act = (what: Promise<unknown>, then?: () => void) => { setActing(true); tried(what.then(then).finally(() => setActing(false))) }
  const save = () => own.save(w.id, { ...(changed ? { code: typed } : {}), ...(named ? { name: name!.trim() } : {}) })
  const saved = () => { setDraft(null); setName(null) }
  const ask = () => act(own.change(w.id, wish.trim(), changed ? typed : undefined), () => { setWish(""); setDraft(null); setOld(null) })
  const shown = w.versions.find((v) => v.number === (old?.number ?? w.version)), kept: readonly Fault[] = changed && !old ? [] : shown?.faults ?? [], faults = picture.faults.length ? picture.faults : kept, blank = faults.some((f) => NOTHING.test(f.kind))
  return (
    <Modal open onOpenChange={() => { if (changed || named) setSure("close"); else onClose() }} title={w.name || w.prompt} description={w.name ? w.prompt : undefined} size="full" tall
      footer={<>
        <Button variant="ghost" className="mr-auto" onClick={() => setSure("delete")}><IconTrash />Delete</Button>
        <Button disabled={acting || busy || !!old || !(changed || named)} onClick={() => act(save(), saved)}><IconDeviceFloppy />Save</Button>
        <Button variant="primary" disabled={acting || !!old || blank || (!w.version && !changed) || (busy && changed)} onClick={() => { if (changed || named) act(save(), () => { saved(); onUse() }); else onUse() }}>Use it</Button>
      </>}>
      <div className="grid gap-4 lg:h-full lg:min-h-0 lg:grid-cols-[minmax(0,11fr)_minmax(0,10fr)] lg:grid-rows-1">
        <div className="flex min-w-0 flex-col gap-3 lg:min-h-0 lg:overflow-y-auto lg:pr-1">
          <div data-still className="relative aspect-[16/10] w-full shrink-0 overflow-hidden rounded-md border border-line bg-raised">
            <canvas ref={picture.ref} role="img" aria-label="The background with sample cards" className={cn("size-full transition-opacity duration-200", !picture.drawn && "opacity-0", picture.stale && "opacity-50")} />
            {picture.drawn ? null : <p role="status" className="absolute inset-0 grid place-items-center p-6 text-center text-fg-3">{busy ? "The picture comes when the program is whole" : !code ? "There is no program yet" : blank ? "No picture: the program has a fault" : "It is being drawn"}</p>}
          </div>
          <How w={w} onStop={() => act(own.stop(w.id))} onMend={() => act(own.mend(w.id))} />
          {faults.length ? <ul className="flex flex-col gap-1 text-sm" aria-label="Faults">{faults.map((f, i) => <li key={i} className="text-pretty text-warn">{f.text}</li>)}</ul> : null}
          {w.versions.length > 1 ? (
            <div role="group" aria-label="Versions" className="flex flex-wrap items-center gap-1.5 text-sm">
              <span className="mr-1 text-fg-3">Versions</span>
              {w.versions.map((v) => {
                const on = v.number === (old?.number ?? w.version)
                return <button key={v.number} type="button" aria-pressed={on} title={`${about(v)}${v.sound === false || v.faults.length ? ", with faults" : ""}`} onClick={() => { if (v.number === w.version) setOld(null); else act(own.version(w.id, v.number).then((code) => setOld({ number: v.number, code }))) }}
                  className={cn("num relative grid size-7 place-items-center rounded-md border", on ? "border-line-strong bg-raised font-semibold" : "border-line text-fg-3 hover:text-fg")}>{v.number}{v.sound === false || v.faults.length ? <span aria-hidden="true" className="absolute top-0.5 right-0.5 size-1.5 rounded-full bg-warn" /> : null}</button>
              })}
              {old ? <Button size="sm" disabled={acting || busy} onClick={() => act(own.back(w.id, old.number), () => { setOld(null); setDraft(null) })}><IconArrowBackUp />Go back to {old.number}</Button> : null}
              {shown ? <span className="min-w-0 basis-full truncate text-fg-3">{about(shown)}</span> : null}
            </div>
          ) : null}
          <Field label={w.version ? "Ask for a change" : "Ask in other words"}>{(c) => <Textarea {...c} rows={3} maxLength={4000} value={wish} placeholder={w.version ? "Larger boats, and the lights warmer" : w.prompt} onChange={(e) => setWish(e.target.value)} onKeyDown={(e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey) && wish.trim() && !busy && !acting && !old) ask() }} />}</Field>
          <div className="flex gap-3 max-sm:flex-col sm:items-start">
            <By mine={w.alias} tries={w.tries} row={w} disabled={acting} onChange={(c) => act(own.save(w.id, c))} />
            <Button className="sm:ml-auto" disabled={busy || acting || !!old || !wish.trim()} onClick={ask}><IconSparkles />{w.version ? "Change it" : "Write it"}</Button>
          </div>
        </div>
        <div className="flex min-w-0 flex-col gap-3 lg:min-h-0">
          <Field label="Name">{(c) => <Input {...c} value={name ?? w.name} maxLength={60} onChange={(e) => setName(e.target.value)} />}</Field>
          <div data-still className="h-96 min-h-0 overflow-hidden rounded-md border border-line lg:h-auto lg:flex-1">
            {busy && w.text ? <Written text={w.text} /> : <CodeEditor path="ground.js" text={code} around={AROUND} invalid={picture.faults.some((f) => f.kind === "script")} setText={(v) => { if (!old && !busy && v !== code) setDraft({ of: w.version, code: v }) }} />}
          </div>
        </div>
      </div>
      <Confirm open={sure === "delete"} onOpenChange={() => setSure("")} title="Delete this background?" description={`“${w.name || w.prompt}” goes with all its versions. Pictures that were made with it stay as they are.`} action="Delete background" onConfirm={async () => { await own.remove(w.id); onClose() }} />
      <Confirm open={sure === "close"} onOpenChange={() => setSure("")} title="Close without saving?" description="What you changed by hand is lost." action="Close without saving" onConfirm={onClose} />
    </Modal>
  )
}
const AROUND = { files: [], run: "none" } as const

/** How the writing goes. */
function How({ w, onStop, onMend }: { w: Whole; onStop(): void; onMend(): void }) {
  const away = useSyncExternalStore(own.subscribe, () => !!own.get().fault)
  // the picture can be used all the same; whether it is worth more tries is for the reader to say
  const busy = moves(w), said = saidOf(w), much = w.written || w.thought, mends = !busy && w.versions.some((v) => v.number === w.version && (v.sound === false || v.faults.length)), broke = w.state === "stopped" || w.state === "failed"
  if (!said && !mends) return null
  return (
    <div className="flex min-h-8 items-center gap-2 text-sm">
      {busy ? <span aria-hidden="true" className="size-1.5 shrink-0 animate-pulse rounded-full bg-ember motion-reduce:animate-none" /> : null}
      <p role="status" className={cn("min-w-0 flex-1", w.state === "failed" ? "text-err" : "text-fg-2")}>{away && busy ? "The server does not answer. It goes on when it is back." : w.state === "failed" && w.error ? w.error : said}{busy && much && !w.why && !away ? <span className="num text-fg-3">, {int(much)} characters{w.written ? "" : " of thinking"}</span> : null}</p>
      {busy ? <Button size="sm" onClick={onStop}><IconPlayerStopFilled />Stop</Button> : mends ? <Button size="sm" onClick={onMend}><IconTool />{w.mended ? "Go on mending" : "Let it be mended"}</Button> : broke ? <Button size="sm" onClick={onMend}><IconReload />Try again</Button> : null}
    </div>
  )
}

/** The answer as it comes; it stays at its end. */
function Written({ text }: { text: string }) {
  const box = useRef<HTMLPreElement>(null)
  useEffect(() => { const b = box.current; if (b) b.scrollTop = b.scrollHeight }, [text])
  return <pre ref={box} aria-label="What is written" tabIndex={0} className="h-full overflow-auto p-3 font-mono text-sm whitespace-pre-wrap">{text}</pre>
}

/** Draws the program a moment after the last key; the picture before stays until then. */
function usePicture(code: string) {
  const ref = useRef<HTMLCanvasElement>(null), [seen, setSeen] = useState<{ code: string; faults: readonly Fault[]; drawn: boolean }>({ code: "", faults: [], drawn: false })
  useEffect(() => {
    if (!code.trim()) return
    const stop = new AbortController(), spec = demo(7, 0.8), timer = setTimeout(() => {
      paintCode(code, spec, stop.signal).then((p) => {
        if (ref.current) sampled(ref.current, p, spec)
        p.picture.close(); setSeen({ code, faults: p.faults, drawn: true })
      }, (e) => { if (!stop.signal.aborted) setSeen((s) => ({ code, faults: e instanceof Unpainted ? e.faults : [{ kind: "script", text: String(e) }], drawn: s.drawn })) })
    }, 400)
    return () => { clearTimeout(timer); stop.abort(new Error("closed")) }
  }, [code])
  return { ref, faults: seen.code === code ? seen.faults : [], drawn: seen.drawn, stale: seen.code !== code || seen.faults.some((f) => NOTHING.test(f.kind)) }
}
