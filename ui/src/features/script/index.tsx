/** The flow of code blocks between a source and the training: put together from ready-made ones or your own, kept as a draft while it is changed, tried on some rows with what goes in and out of every block, and only then put to use. */
import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react"
import { cn } from "cn"
import { IconArrowDown, IconArrowUp, IconCopy, IconRefresh, IconTrash } from "@tabler/icons-react"

import { ApiError, api } from "@/api/client"
import { Button, IconButton } from "@/components/ui/button"
import { Field, Input, Switch } from "@/components/ui/fields"
import { Select } from "@/components/ui/select"
import { Confirm, Modal, Sheet } from "@/components/ui/overlay"
import { ErrorNote, Skeleton } from "@/components/ui/panel"
import { Segmented } from "@/components/ui/segmented"
import { Swap } from "@/components/motion"
import { still } from "@/components/motion/clock"
import { errorText } from "@/features/models/domain"
import { duration, int } from "@/lib/format"
import { WhoDoes } from "@/features/engine/helper-panel"
import { Change, Editor } from "./Code"
import { Gallery } from "./Gallery"
import { PassedRows, PlainRows } from "./Passed"
import { Rail, type Stop } from "./Rail"
import { samePlace, useChanged } from "./open"
import {
  asksModel, blockName, BLOCKS_MAX, checkText, CODE, columnsOf, costText, countsText, fitted, freeId, isTried, RETURNS, sent, settingsOf, takesMany, withSetting,
  type Block, type BlockRun, type Draft, type Place, type Ready, type Row, type Script,
} from "./domain"

export { MovedFields } from "./Moved"
export { SmallWay, Way, type Stage } from "./Way"
export { changed, useChanged, useOpenPage, type OpenField, type Values } from "./open"
export { BLOCK_CHANGE } from "./Code"
export { askedText, blocksWaiting, countsText, every, sent, startBlock, type Block, type Counts, type Draft, type Script } from "./domain"

const SAVE_MS = 800, LOOK_MS = 1500
type Text = Pick<Script, "blocks" | "read">
const plain = (t: Text) => JSON.stringify({ ...sent(t), blocks: sent(t).blocks.map((b) => ({ ...b, name: b.name.trim().split(/\s+/).join(" ") })) })
const same = (a: Text, b: Text) => plain(a) === plain(b)
/** With what the server put into the blocks that lacked it: the limits of ask(), the rows at a time. */
const filled = (t: Text, by: Block[]): Text => ({ ...t, blocks: t.blocks.map((b) => { const got = by.find((x) => x.id === b.id); return got ? { ...b, asks: got.asks, batch: got.batch } : b }) })

/** `use`: the tried flow goes to work, or null: none any more. `action`: what that is called. `rows`: how many there are for it, for the estimate of what asking a model takes. `start`: the blocks to begin with where none are yet. */
export function FlowSheet({ place, rows, action, start, use, onClose }: { place: Place; rows?: number; action: string; start?: Omit<Block, "id">[]; use(script: Script | null): Promise<void> | void; onClose(): void }) {
  const [draft, setDraft] = useState<Draft | null>(null), [now, setNow] = useState<Text>({ blocks: [] })
  const [first, setFirst] = useState<{ rows: Row[] | null; why: string }>({ rows: null, why: "" }), [ready, setReady] = useState<Ready | null>(null)
  const [at, setAt] = useState("in"), [adding, setAdding] = useState<number | null>(null), [naming, setNaming] = useState(false), [asking, setAsking] = useState(false)
  const [busy, setBusy] = useState(""), [error, setError] = useState(""), [newer, setNewer] = useState<Draft | null>(null)
  const where = useRef(place), latest = useRef({ draft, now }), last = useRef<Promise<unknown>>(Promise.resolve()), begin = useRef(start)
  useLayoutEffect(() => { latest.current = { draft, now } })
  const failed = (e: unknown) => {
    const other = e instanceof ApiError && e.status === 409 ? (e.data as { draft?: Draft } | null)?.draft : undefined
    if (other) setNewer(other)
    else setError(errorText(e))
  }
  const run = async (what: string, go: () => Promise<void>) => {
    setBusy(what); setError("")
    try { await go() } catch (e) { failed(e) } finally { setBusy("") }
  }
  const load = useCallback((got: Draft) => {
    const blocks = got.version || got.blocks.length ? got.blocks : (begin.current ?? []).map((b, n) => ({ ...b, id: `b${n + 1}` }))
    setDraft(got); setNow({ blocks, read: got.read ?? null }); setNewer(null)
    setAt((a) => (a === "in" || a === "out" || blocks.some((b) => b.id === a) ? a : "in"))
  }, [])
  useEffect(() => {
    let gone = false
    const ask = where.current
    void api.scripts.read({ ...ask }).then((got) => {
      if (gone) return
      load(got as Draft)
      // the rows come from the source itself and may take a moment
      void api.scripts.read({ ...ask, rows: "3" }).then((r) => { if (!gone) setFirst({ rows: (r as Draft).rows ?? [], why: "" }) }, (e) => { if (!gone) setFirst({ rows: [], why: errorText(e) }) })
    }, (e) => { if (!gone) setError(errorText(e)) })
    void api.scripts.ready({ for: ask.for, at: ask.at }).then((got) => { if (!gone) setReady(got as Ready) }, () => undefined)
    return () => { gone = true }
  }, [load])
  // one write after the other: each is made from the version before it
  const write = useCallback((next?: Text): Promise<Draft> => {
    const go = last.current.catch(() => undefined).then(async () => {
      const { draft: was, now: typed } = latest.current, to = next ?? typed
      if (next === undefined && was!.version && same(to, was!)) return was!
      const got = (await api.scripts.write({ ...where.current, ...sent(to), version: was!.version })) as Draft
      latest.current = { ...latest.current, draft: got }
      setDraft(got)
      setNow((t) => (same(t, to) ? filled(t, got.blocks) : t))
      return got
    })
    last.current = go
    return go
  }, [])
  const pending = draft?.before ?? null, unsaved = !!draft && pending === null && !newer && !same(now, draft)
  useEffect(() => {
    if (!unsaved || busy || error) return
    const timer = setTimeout(() => void write().catch(failed), SAVE_MS)
    return () => clearTimeout(timer)
  }, [unsaved, now, busy, error, write])
  const open = useRef(unsaved)
  useLayoutEffect(() => { open.current = unsaved })
  useEffect(() => () => { if (open.current) void write().catch(() => undefined) }, [write])     // closed before it was kept
  useChanged((c) => {
    if (c.place && samePlace(c.place, where.current)) void api.scripts.read({ ...where.current }).then((got) => { if (open.current) setNewer(got as Draft); else load(got as Draft) }, (e) => setError(errorText(e)))
  })
  // a run over everything is followed while it goes on
  const going = !!draft?.run && !draft.run.over
  useEffect(() => {
    if (!going) return
    const timer = setInterval(() => void api.scripts.read({ ...where.current }).then((got) => setDraft((d) => d && { ...d, run: (got as Draft).run }), () => undefined), LOOK_MS)
    return () => clearInterval(timer)
  }, [going])

  const { blocks } = now, change = (next: Block[]) => { setNow((t) => ({ ...t, blocks: next })); setError("") }
  const edit = (id: string, to: Partial<Block>) => change(blocks.map((b) => (b.id === id ? { ...b, ...to } : b)))
  const index = blocks.findIndex((b) => b.id === at), block = blocks[index] as Block | undefined
  const tried = !!draft && pending === null && isTried(draft, blocks, now.read), fresh = !!draft && draft.last?.sha === draft.sha && !unsaved
  const inTry = (id: string) => draft?.last?.blocks?.find((b) => b.id === id)
  const inUse = !!draft?.run && draft.run.sha === draft.sha && !unsaved
  const inRun = (id: string) => (inUse ? draft!.run!.blocks.find((b) => b.id === id) : undefined)
  /** What goes into block n: what the last try left of the block before it, or the source's first rows. */
  const given = (n: number): Row[] => {
    for (let k = n - 1; k >= 0; k--) {
      if (blocks[k].off) continue
      const got = inTry(blocks[k].id)?.rows.flatMap((r) => r.after)
      if (got?.length) return got.slice(0, 20)
      break
    }
    return first.rows ?? []
  }
  const add = (some: Omit<Block, "id">[], n: number) => {
    const next = [...blocks]
    let i = n, made = ""
    for (const b of some) { next.splice(i++, 0, { ...b, id: freeId(next), text: fitted(b.text, given(n), made) }); made += b.text }
    change(next.slice(0, BLOCKS_MAX)); setAdding(null); setAt(next[n].id); toPanel()
  }
  const move = (n: number, by: number) => { const next = [...blocks]; next.splice(n + by, 0, ...next.splice(n, 1)); change(next) }
  const tryIt = () => run("try", async () => {
    await write()
    const got = (await api.scripts.try({ ...place })) as Draft
    setDraft(got)
    setAdding(null)
    const why = got.last?.check?.why, dry = why ? got.last?.blocks?.find((b) => b.in && !b.out)?.id : undefined       // nothing came out of this one: that is the place to put it right
    setAt((a) => got.last?.block ?? dry ?? (a === "in" || why ? "out" : a))
    setTimeout(() => { const el = document.getElementById("flow-result"); if (el) el.scrollIntoView?.({ block: "nearest", behavior: still() ? "auto" : "smooth" }); else toPanel() }, 60)
  })
  const settle = (to: Text) => run("settle", async () => { load(await write(to)) })
  const toWork = () => run("use", async () => { await use({ ...sent(now), sha: draft!.sha } as Script); onClose() })

  const stops: Stop[] = draft ? [
    { id: "in", name: place.at ? "Facts come in" : "Rows come in", note: first.rows === null ? "reading the first rows" : first.why ? "could not be read" : now.read ? `the first ${int(now.read)}` : columnsOf(first.rows).join(", ") || "none", tone: first.why ? "err" : "read", live: first.rows === null, out: stopIn(draft, blocks, inRun, inTry, fresh) },
    ...blocks.map((b, n): Stop => {
      const did = inRun(b.id), test = fresh ? inTry(b.id) : undefined, got = did ?? test, broke = fresh && draft.last?.block === b.id, broken = inUse && draft.run!.block === b.id
      return {
        id: b.id, name: blockName(b, n), off: b.off, live: !!did && !draft.run!.over && !did.done, out: b.off ? undefined : got?.out,
        tone: b.off ? "neutral" : broke || broken ? "err" : got?.failed ? "warn" : got ? "ok" : "neutral",
        note: b.off ? "switched off" : broke || broken ? "stopped here" : got ? noteOf(got, !!did) : b.text.trim() ? "not tried yet" : "empty",
      }
    }),
    { id: "out", name: place.at ? "What the sieve gets" : "What is learnt from", note: !blocks.length ? "nothing changed" : inUse && draft.run!.over && !draft.run!.error ? `${int(draft.run!.blocks.at(-1)?.out ?? 0)} came out` : fresh && draft.last?.check ? (draft.last.check.why ? "nothing can be used yet" : `${int(draft.last.check.kept)} taken of ${int(draft.last.out ?? 0)} tried`) : "not tried yet", tone: fresh && draft.last?.check ? (draft.last.check.why ? "warn" : "ok") : "neutral" },
  ] : []
  return (
    <Sheet beside open onOpenChange={(o) => { if (!o && busy !== "use") onClose() }} className="max-w-300" title={place.at ? "Change the facts" : "Prepare the rows"}
      description={`Blocks of Python, one after the other, ${place.at ? "between the facts that a model picked and the sieve" : "between the source and what is learnt"}. They run on this server with no network and no files.`}
      footer={draft ? <>
        {pending !== null ? <p className="min-w-0 text-sm text-pretty text-fg-3 max-sm:basis-full sm:text-right">Accept or undo the change, then try it.</p> : null}
        {!tried && blocks.some((b) => !b.off) && pending === null && !draft.problem ? <p className="min-w-0 text-sm text-pretty text-fg-3 max-sm:basis-full sm:text-right">{fresh && draft.last?.error ? "The try stopped with an error." : fresh && draft.last?.check?.why ? `Not usable yet: ${draft.last.check.why}.` : "Try them first, then they can be used."}</p> : null}
        <Button variant={tried || pending !== null ? "secondary" : "primary"} disabled={!!busy || !!draft.problem || !blocks.some((b) => !b.off) || pending !== null} onClick={() => void tryIt()}>{busy === "try" ? "Trying…" : "Try on 20 rows"}</Button>
        <Button variant={tried ? "primary" : "secondary"} disabled={!!busy || !tried} onClick={() => void toWork()}>{action}</Button>
      </> : null}>
      {!draft ? error ? null : <Skeleton className="h-64" /> : (
        <div className="@container flex flex-col gap-4">
          {draft.problem ? <p role="alert" className="text-sm text-pretty text-warn">Not possible here: {draft.problem}.</p> : null}
          {newer ? <ErrorNote action={<Button size="sm" onClick={() => load(newer)}>Show the newer one</Button>}>The blocks were changed somewhere else in the meantime. Yours are still here; the newer ones replace them when you show them.</ErrorNote> : null}
          {pending !== null ? <Change before={pending.blocks} now={draft.blocks} busy={!!busy} accept={() => void settle(draft)} undo={() => void settle(pending)} /> : (
            <div className="grid gap-x-6 gap-y-4 @4xl:grid-cols-[17rem_minmax(0,1fr)]">
              <div className="flex flex-col gap-2 self-start @4xl:sticky @4xl:top-0">
                <Rail label="The way of the rows" stops={stops} at={adding === null ? at : ""} adding={adding} pick={(id) => { setAt(id); setAdding(null); toPanel() }} add={blocks.length < BLOCKS_MAX && busy !== "use" ? (n) => { setAdding(n); toPanel() } : undefined} />
                {blocks.length ? <Button size="sm" variant="ghost" className="self-start" onClick={() => setNaming(true)}>Keep this flow to use it elsewhere</Button> : null}
                {draft.kept ? <Button size="sm" variant="ghost" className="-mt-1 self-start" disabled={!!busy} onClick={() => void run("use", async () => { await use(null); onClose() })}>Do without blocks</Button> : null}
              </div>
              <div id="flow-panel" className="min-w-0 scroll-mt-2"><Swap id={adding === null ? at : "add"} order={adding === null ? (at === "in" ? 0 : at === "out" ? 99 : index + 1) : adding + 0.5} className="flex flex-col gap-4">
                {adding !== null || (!blocks.length && at !== "in") ? <Gallery ready={ready} full={BLOCKS_MAX - blocks.length} add={(some) => add(some, adding ?? 0)} drop={(id) => void run("flows", async () => setReady((await api.scripts.dropFlow({ for: place.for, at: place.at, id })) as Ready))} />
                  : at === "in" ? <>
                    <Incoming first={first} />
                    {!blocks.length ? <Button variant="primary" className="self-start" onClick={() => setAdding(0)}>Add the first block</Button> : null}
                    {place.at ? null : <Field label="Rows taken at most (optional)" hint="Blocks that see all rows together need this for a large source.">
                      {(c) => <Input {...c} inputMode="numeric" className="num w-32" value={now.read ?? ""} onChange={(e) => { const n = Number(e.target.value.replace(/\D/g, "")); setNow((t) => ({ ...t, read: n ? Math.min(n, 1_000_000) : null })) }} />}
                    </Field>}
                  </>
                  : block ? <BlockPanel key={block.id} block={block} n={index} of={blocks.length} draft={draft} given={given(index)} rows={rows} busy={!!busy} test={inTry(block.id)} did={inRun(block.id)} stale={!fresh}
                    edit={(to) => edit(block.id, to)} move={(by) => move(index, by)} remove={() => setAsking(true)} copy={() => add([{ ...block, name: `${blockName(block, index)} again`.slice(0, 60) }], index + 1)}
                    again={place.source || place.job ? () => void run("again", async () => { setDraft((await api.scripts.again({ ...place, block: block.id })) as Draft) }) : undefined} />
                  : <Outcoming draft={draft} fresh={fresh} place={place} rows={rows} />}
              </Swap></div>
            </div>
          )}
        </div>
      )}
      {error ? <div className="mt-4"><ErrorNote>{error}</ErrorNote></div> : null}
      {naming ? <NameFlow onClose={() => setNaming(false)} save={async (name) => { setReady((await api.scripts.saveFlow({ for: place.for, at: place.at, name, blocks: sent(now).blocks })) as Ready); setNaming(false) }} /> : null}
      <Confirm open={asking} onOpenChange={setAsking} title={block ? `Remove ${blockName(block, index)}?` : ""} action="Remove block" description="Its code goes with it. To leave it out for a while, switch it off instead."
        onConfirm={() => { change(blocks.filter((b) => b.id !== at)); setAt(blocks[index - 1]?.id ?? "in") }} />
    </Sheet>
  )
}

/** On a narrow screen the chosen stop lies below the way, and after a long panel its start is above the screen: go there. */
const toPanel = () => setTimeout(() => {
  const el = document.getElementById("flow-panel")
  const top = el?.getBoundingClientRect().top ?? 0
  if (el && (top > innerHeight / 2 || top < (el.closest(".overflow-y-auto")?.getBoundingClientRect().top ?? 0))) el.scrollIntoView?.({ behavior: still() ? "auto" : "smooth" })
}, 60)
const noteOf = (b: BlockRun, all: boolean) => `${int(b.in)} in, ${int(b.out)} out${b.failed ? `, ${int(b.failed)} failed` : ""}${all ? "" : " tried"}`
/** The rows that came into the first block, for the width of the first band. */
const stopIn = (draft: Draft, blocks: Block[], inRun: (id: string) => BlockRun | undefined, inTry: (id: string) => BlockRun | undefined, fresh: boolean) => {
  const one = blocks.find((b) => !b.off)
  return one && draft ? (inRun(one.id) ?? (fresh ? inTry(one.id) : undefined))?.in : undefined
}

function Incoming({ first }: { first: { rows: Row[] | null; why: string } }) {
  return (
    <section aria-label="The first rows" className="flex flex-col gap-2">
      <p className="text-sm text-pretty text-fg-3">This is what the first block gets. Each name is a column.</p>
      {first.why ? <ErrorNote>The first rows could not be read: {first.why}</ErrorNote> : first.rows ? first.rows.length ? <PlainRows label="The first rows" rows={first.rows} /> : <p className="text-sm">There are no rows yet.</p> : <Skeleton className="h-48" />}
    </section>
  )
}

function Outcoming({ draft, fresh, place, rows }: { draft: Draft; fresh: boolean; place: Place; rows?: number }) {
  const t = draft.last, most = draft.blocks.reduce((n, b) => n + (b.off ? 0 : b.asks?.run ?? 0), 0), cost = t ? costText(t, rows, most) : null
  return (
    <section aria-label="The last try" className="flex flex-col gap-2">
      <p className="text-sm text-pretty text-fg-3">{RETURNS[place.at ?? place.for]}</p>
      {!t ? <p className="text-sm">Try the blocks on 20 rows to see what comes out.</p> : <>
        <p role="status" className="num text-sm">{t.error ? "The flow does not run." : `${countsText(t)}${t.seconds != null ? `, in ${duration(t.seconds)}` : ""}.`}{fresh ? null : <span className="text-warn"> The blocks have changed since: try them again.</span>}</p>
        {t.error ? <p role="alert" className="font-mono text-sm text-err [overflow-wrap:anywhere]">{t.error}</p> : <p className={t.check?.why ? "text-sm text-pretty text-warn" : "num text-sm text-pretty text-fg-3"}>{checkText(t)}</p>}
        {cost ? <p className="num text-sm text-pretty text-fg-3">{cost.text}{cost.over ? <span className="text-warn"> That is more than the limit of questions in all: the run would end there.</span> : null}</p> : null}
        <PassedRows label="Before and after all blocks" rows={t.rows.map((r) => ({ ...r, of: 1, made: r.after.length }))} />
      </>}
    </section>
  )
}

function BlockPanel({ block: b, n, of, draft, given, rows, busy, test, did, stale, edit, move, remove, copy, again }: {
  block: Block; n: number; of: number; draft: Draft; given: Row[]; rows?: number; busy: boolean; test?: BlockRun; did?: BlockRun; stale: boolean
  edit(to: Partial<Block>): void; move(by: number): void; remove(): void; copy(): void; again?(): void
}) {
  const settings = settingsOf(b.text), columns = columnsOf(given), many = takesMany(b.text), asks = asksModel(b.text) ? b.asks ?? { row: draft.asks.row.default, run: draft.asks.run.default } : null
  const [view, setView] = useState<"try" | "run">("try"), shown = view === "run" && did ? did : test, cost = asks && test ? costText(test, rows, asks.run) : null
  const batch = b.batch ?? draft.batch.default, broke = !stale && draft.last?.block === b.id ? draft.last.error : null
  return (
    <>
      <div className="flex flex-wrap items-end gap-2">
        <Field label="Name" className="min-w-48 flex-1">{(c) => <Input {...c} maxLength={60} placeholder={`Block ${n + 1}`} value={b.name} onChange={(e) => edit({ name: e.target.value })} />}</Field>
        <div className="flex h-9 items-center gap-1">
          <label className="mr-2 flex items-center gap-2 text-sm">{b.off ? "Off" : "On"}<Switch label={`${blockName(b, n)} on or off`} checked={!b.off} onCheckedChange={(on) => edit({ off: !on })} /></label>
          <IconButton label="Move up" disabled={!n} onClick={() => move(-1)}><IconArrowUp /></IconButton>
          <IconButton label="Move down" disabled={n === of - 1} onClick={() => move(1)}><IconArrowDown /></IconButton>
          <IconButton label="Copy block" disabled={of >= BLOCKS_MAX} onClick={copy}><IconCopy /></IconButton>
          <IconButton label="Remove block" onClick={remove}><IconTrash /></IconButton>
        </div>
      </div>
      {settings.length ? (
        <div className="flex flex-wrap gap-x-4 gap-y-3" role="group" aria-label="Settings">
          {settings.map((s) => {
            const set = (v: string | number | boolean) => edit({ text: withSetting(b.text, s.name, v) })
            return typeof s.value === "boolean"
              ? <label key={s.name} className="flex flex-col gap-1.5 text-sm font-medium text-fg-2">{s.label}<span className="flex h-9 items-center"><Switch label={s.label} checked={s.value} onCheckedChange={set} /></span></label>
              : (
                <Field key={s.name} label={s.label} hint={s.hint || undefined} className={typeof s.value === "number" ? "w-32" : s.column ? "w-48" : "min-w-56 flex-1"}
                  error={s.column && s.value !== "" && columns.length && !columns.includes(String(s.value)) ? "The rows have no such column" : undefined}>
                  {(c) => s.column && columns.length ? (
                    <Select {...c} value={String(s.value)} onChange={set}
                      options={[...new Set([String(s.value), ...columns, ""])].map((v) => ({ value: v, title: v || "None", about: v ? undefined : "The step goes without it." }))} />
                  ) : typeof s.value === "number" ? <NumberInput {...c} value={s.value} set={set} /> : <Input {...c} value={String(s.value)} onChange={(e) => set(e.target.value)} />}
                </Field>
              )
          })}
        </div>
      ) : null}
      <Editor text={b.text} setText={(text) => edit({ text })} />
      <p className="text-sm text-pretty text-fg-3">{CODE} <code className="font-mono">ask(prompt, system=None, schema=None, max_tokens=1000)</code> puts a question to a model and returns its text, or a dict when a JSON schema is given.</p>
      {asks ? <WhoDoes jobs={["data-script"]} /> : null}
      <div className="flex flex-wrap gap-x-6 gap-y-4">
        {many ? <Field label="Rows at a time" hint="0 means all together, in one process.">{(c) => <NumberInput {...c} value={batch} set={(v) => edit({ batch: v })} range={draft.batch} />}</Field> : null}
        {!many || batch ? <Field label="Processes" hint="So many work side by side. The engine goes first.">{(c) => <NumberInput {...c} value={b.workers} set={(v) => edit({ workers: v })} range={draft.workers} />}</Field> : null}
        {asks ? <>
          <Field label="Questions a row">{(c) => <NumberInput {...c} value={asks.row} set={(v) => edit({ asks: { ...asks, row: v } })} range={draft.asks.row} />}</Field>
          <Field label="Questions in all" hint="The run ends there. What was answered is kept and not asked again.">{(c) => <NumberInput {...c} value={asks.run} set={(v) => edit({ asks: { ...asks, run: v } })} range={draft.asks.run} />}</Field>
        </> : null}
      </div>
      <section id="flow-result" aria-label="What it does to the rows" className={cn("flex flex-col gap-2 border-t border-line pt-3", broke ? null : "min-h-[min(24rem,60vh)]")}>
        <div className="flex flex-wrap items-center gap-2">
          {did ? <Segmented<"try" | "run"> label="Which rows to show" value={view} onChange={setView} options={[{ value: "try", label: "The try" }, { value: "run", label: "Last full run" }]} /> : null}
          <p role="status" className="num min-w-0 flex-1 basis-60 text-sm">{broke ? "It stopped here." : b.off ? "Switched off: the rows go past it." : shown ? `${countsText(shown)}${shown.seconds ? `, ${duration(shown.seconds)} of work` : ""}${shown.reused ? `, ${int(shown.reused)} reused from before` : ""}.` : "Not tried yet: this shows the rows that go in and what comes out."}{shown && stale && shown === test ? <span className="text-warn"> The blocks have changed since.</span> : null}</p>
          {did && again ? <Button size="sm" disabled={busy || !draft.run?.over} onClick={again}><IconRefresh />Run this block again</Button> : null}
        </div>
        {broke ? <p role="alert" className="font-mono text-sm text-err [overflow-wrap:anywhere]">{broke}</p> : null}
        {cost ? <p className="num text-sm text-pretty text-fg-3">{cost.text}{cost.over ? <span className="text-warn"> That is more than the limit of questions in all: the run would end there.</span> : null}</p> : null}
        {shown?.rows.length && !b.off ? <PassedRows label="Before and after" rows={shown.rows} /> : null}
      </section>
    </>
  )
}

/** A whole or decimal number that may be typed freely; it counts once it is one, inside its range. */
function NumberInput({ value, set, range, ...c }: { value: number; set(v: number): void; range?: { min: number; max: number }; id?: string }) {
  const [typed, setTyped] = useState<string | null>(null), good = (t: string) => t.trim() !== "" && Number.isFinite(Number(t)) && (!range || (Number.isInteger(Number(t)) && Number(t) >= range.min && Number(t) <= range.max))
  return <Input {...c} inputMode="decimal" className="num w-28" aria-invalid={typed !== null && !good(typed) ? true : undefined} title={range ? `${int(range.min)} to ${int(range.max)}` : undefined} value={typed ?? String(value)}
    onChange={(e) => { setTyped(e.target.value); if (good(e.target.value)) set(Number(e.target.value)) }} onBlur={() => setTyped(null)} />
}

function NameFlow({ save, onClose }: { save(name: string): Promise<void>; onClose(): void }) {
  const [name, setName] = useState(""), [error, setError] = useState("")
  return (
    <Modal open beside onOpenChange={(o) => { if (!o) onClose() }} title="Keep this flow" description="Its blocks can then be added to any other source, from the list where blocks are added." footer={<><Button onClick={onClose}>Cancel</Button><Button type="submit" form="name-flow" variant="primary" disabled={!name.trim()}>Keep flow</Button></>}>
      <form id="name-flow" onSubmit={(e) => { e.preventDefault(); void save(name.trim()).catch((x) => setError(errorText(x))) }}>
        <Field label="Name" error={error || undefined}>{(c) => <Input {...c} autoFocus maxLength={60} value={name} onChange={(e) => setName(e.target.value)} />}</Field>
      </form>
    </Modal>
  )
}
