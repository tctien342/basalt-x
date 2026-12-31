/** Where the time of one output token goes: measure some windows, watch one of them, its steps, its layers, and what changed since an earlier measurement. */
import { useEffect, useMemo, useRef, useState, type KeyboardEvent, type ReactNode } from "react"
import { IconCopy, IconPlayerPlay, IconPlayerStopFilled } from "@tabler/icons-react"
import { cn } from "cn"

import { api, ApiError } from "@/api/client"
import type { ProfileResult, ProfileStage } from "@/api/types"
import { Progress, Roll } from "@/components/motion"
import { Button } from "@/components/ui/button"
import { Field } from "@/components/ui/fields"
import { Legend, Meter } from "@/components/ui/meter"
import { Empty, ErrorNote, Panel, Skeleton } from "@/components/ui/panel"
import { Segmented } from "@/components/ui/segmented"
import { Select } from "@/components/ui/select"
import { Tip } from "@/components/ui/tooltip"
import type { AliasesData } from "@/features/models/domain"
import { streamReply } from "@/features/models/stream"
import { ago, aliasName, fixed, int, isNum, percent } from "@/lib/format"
import { useNow } from "@/lib/useNow"
import { usePoll } from "@/lib/usePoll"
import { AsOf } from "./as-of"
import { copyText, message } from "./copy"
import { byRows, compare, cost, drafts, idle, inShort, keep, KEEP, kindWord, laneName, LAYER_PARTS, layerMs, loadKept, mainPoint, perWords, setOf, signedMs, split, stageWords, textOf, waits, when, type Change, type Per } from "./profile-data"
import { STRIPES, Timeline } from "./profile-timeline"

const WINDOWS = ["32", "64", "128"] as const
/** Always the same one, so that two measurements can be compared; long enough for 128 windows. */
const PROMPT = "Write a complete Python module with a cache that has a size limit and a time limit for each entry: the class with type hints and docstrings, then a pytest suite of at least 30 tests, one for each behaviour. Code only."
/** A window writes up to about six tokens; the reply is ended as soon as the windows are measured. */
const TOKENS_A_WINDOW = 8
const HOUR = 3_600_000

const FILL: Record<string, string> = { gpu0: "bg-gpu0", gpu1: "bg-gpu1", cpu: "bg-ram" }
const fill = (lane: string, stage?: string) => (stage && waits(stage) ? STRIPES : FILL[lane] ?? "bg-fg-2")
/** The steps of a layer on the main card, told apart by depth and by their order. */
const PARTS: Record<(typeof LAYER_PARTS)[number], string> = { mixer: "bg-gpu0", router: "bg-gpu0/25", shared: "bg-gpu0/85", experts0: "bg-gpu0/55", wait: STRIPES }

export default function ProfileView() {
  const pace = useRef(HOUR)   // it is read again and again only while something is measured
  // no try around it: the React Compiler leaves a component with such a block as it is, and this one has 48 layers to draw
  const feed = usePoll("engine-profile", () => api.control.profile().then((r) => {
    pace.current = r.available && r.state && r.state !== "off" ? 500 : r.as_of_s ? 2000 : HOUR
    return r
  }, (e) => {
    if (pace.current < HOUR) pace.current = 2000
    throw e
  }), { intervalMs: () => pace.current })
  const { data, error } = feed, result = data?.result ?? null
  const [per, setPer] = useState<Per>("token"), [jump, setJump] = useState<{ layer: number } | null>(null)
  const [kept, setKept] = useState(loadKept), [against, setAgainst] = useState<string | null>(null)
  useEffect(() => { if (result) setKept((was) => (was.some((r) => r.at === result.at) ? was : keep(was, result))) }, [result])

  if (error instanceof ApiError && error.status === 404) return <Panel title="Profile"><Empty title="This server cannot measure this">It is an older one, without the profile of the engine. Update the server to see where the time goes.</Empty></Panel>
  if (!data) return error ? (
    <Panel title="Profile"><ErrorNote action={<Button size="sm" onClick={feed.refresh}>Retry</Button>}>The profile could not be read: {message(error)}</ErrorNote></Panel>
  ) : <Skeleton className="h-72" />
  if (!data.available) return <Panel title="Profile"><Empty title="This engine cannot measure this">{data.why || "It does not say why."}</Empty></Panel>

  const others = kept.filter((r) => r.at !== result?.at), was = against === "" ? undefined : others.find((r) => String(r.at) === against) ?? (against === null ? others[0] : undefined)
  const unit = <Segmented<Per> label="Figures for" value={per} onChange={setPer} options={[{ value: "token", label: "A token" }, { value: "window", label: "A window" }]} />
  return (
    <div className="grid gap-4">
      <AsOf s={data.as_of_s} />
      <Measure state={data.state ?? "off"} want={data.want ?? 0} done={data.done ?? 0} last={result?.at} refresh={feed.refresh} />
      {error ? <ErrorNote action={<Button size="sm" onClick={feed.refresh}>Retry</Button>}>The last reading failed; this is the one before: {message(error)}</ErrorNote> : null}
      {result ? <>
        <Token r={result} actions={<>{unit}<Button size="sm" onClick={() => void copyText(textOf(result, per, was), "Profile copied as text")}><IconCopy />Copy as text</Button></>} />
        {result.sample?.spans.length ? <Timeline key={result.at} result={result} sample={result.sample} jump={jump} />
          : <Panel title="One window, moving"><Empty title="No single window was kept">The figures below are there all the same. Measure again to see one window.</Empty></Panel>}
        <Where r={result} per={per} />
        {result.layers?.length ? <Layers r={result} per={per} onPick={result.sample?.spans.length ? (layer) => setJump({ layer }) : undefined} /> : null}
        <Compare r={result} per={per} others={others} was={was} onPick={setAgainst} />
      </> : data.state === "off" || !data.state ? (
        <Panel title="One output token"><Empty title="Nothing is measured yet">Measure the next reply, or let the page send a test prompt. Then you see here what one output token costs and which step takes the time.</Empty></Panel>
      ) : null}
    </div>
  )
}

function Measure({ state, want, done, last, refresh }: { state: "off" | "waiting" | "running"; want: number; done: number; last?: number; refresh(): void }) {
  const feed = usePoll("models-aliases", async () => (await api.lora.aliases()) as unknown as AliasesData, { intervalMs: 10_000 })
  const [windows, setWindows] = useState<(typeof WINDOWS)[number]>("64"), [alias, setAlias] = useState(""), [note, setNote] = useState("")
  /** The alias that answers the test prompt now. */
  const [test, setTest] = useState<string | null>(null), [busy, setBusy] = useState(false), reply = useRef<AbortController | null>(null), before = useRef(last)
  const base = feed.data?.base, on = state !== "off", served = (feed.data?.aliases ?? []).filter((a) => a.served && (a.status === "live" || a.status === "testing"))
  const options = [{ value: "", title: "The next reply", about: "Whoever asks next, with their own prompt" },
    ...served.map((a) => ({ value: a.name, title: a.name === base ? `${aliasName(a.name, base)} (the model itself)` : aliasName(a.name, base), group: "A test prompt, answered by" }))]
  // the windows are measured: nobody reads the rest of the test reply
  useEffect(() => { if (test && last !== before.current) reply.current?.abort() }, [test, last])

  const start = async () => {
    const n = Number(windows), own = new AbortController()
    setNote(""); setBusy(true)
    before.current = last
    try { await api.control.setProfile(n) } catch (e) {
      setNote(e instanceof ApiError && e.status === 409 ? `Cannot measure now: ${e.message}` : `The measurement did not start: ${message(e)}`)
      return
    } finally { setBusy(false); refresh() }
    if (!alias) return
    reply.current = own
    setTest(alias)
    let ended = ""
    try {
      await streamReply(alias, [{ role: "user", content: PROMPT }], 0, own.signal, () => {}, { max_tokens: n * TOKENS_A_WINDOW, tool_choice: "none" })
      // the number of windows is the most: a reply that ends before gives what there is
      const now = await api.control.setProfile(0)
      if (!now.result || now.result.at === before.current) ended = "The reply was too short to measure even one window."
    } catch (e) { if (!own.signal.aborted) ended = `The test prompt failed, so the measurement was stopped: ${message(e)}` }
    // else it would go on with the reply of somebody else
    if (ended) { setNote(ended); await api.control.setProfile(0).catch(() => {}) }
    setTest(null); refresh()
  }
  const cancel = async () => {
    reply.current?.abort()
    setBusy(true)
    try { await api.control.setProfile(0) } catch (e) { setNote(`It could not be stopped: ${message(e)}`) }
    setBusy(false); refresh()
  }
  return (
    <Panel title="Measure" signal={last ?? 0} light="var(--ok)">
      <div className="flex flex-wrap items-end gap-x-4 gap-y-3">
        <Field label="What to measure" className="w-full sm:w-72">{(c) => <Select {...c} className="w-full" value={alias} onChange={setAlias} disabled={on || busy || !!test} options={options} />}</Field>
        <div className="flex min-w-0 flex-col gap-1.5">
          <span className="text-sm font-medium text-fg-2">Windows at most</span>
          <Segmented<(typeof WINDOWS)[number]> label="How many windows" className="h-9 items-center" value={windows} onChange={setWindows} options={WINDOWS.map((v) => ({ value: v, label: v }))} />
        </div>
        {on || test ? <Button disabled={busy} onClick={() => void cancel()}><IconPlayerStopFilled />{busy ? "Stopping…" : "Stop"}</Button> : <Button variant="primary" disabled={busy} onClick={() => void start()}><IconPlayerPlay />{busy ? "Starting…" : "Measure"}</Button>}
        {on ? (
          <div className="min-w-48 flex-1 pb-1">
            <p role="status" className="num mb-1.5 text-sm text-fg-2">{state === "waiting" ? (test ? "The test prompt is being read" : "Waiting: it begins when the next reply is written") : `Window ${int(done)} of at most ${int(want)}`}</p>
            <Progress value={state === "running" && want > 0 ? done / want : null} label="Windows measured" />
          </div>
        ) : null}
      </div>
      <p className="mt-3 text-sm text-pretty text-fg-3">Replies are a little slower while it measures; it ends by itself, or with the reply. A window is one pass through the model for one or more tokens at once.</p>
      {note ? <div className="mt-3"><ErrorNote>{note}</ErrorNote></div> : null}
    </Panel>
  )
}

const Fact = ({ name, value, children }: { name: string; value: string; children?: ReactNode }) => (
  <div className="min-w-0">
    <dt className="text-sm text-fg-3">{name}</dt>
    <dd className="num text-lg font-medium">{value}</dd>
    {children ? <dd className="num text-sm text-pretty text-fg-3">{children}</dd> : null}
  </div>
)

/** The main figure: what one output token costs, and what the drafts do for it. */
function Token({ r, actions }: { r: ProfileResult; actions: ReactNode }) {
  const token = cost(r, r.ms, "token"), d = drafts(r), rows = byRows(r), top = Math.max(...rows.map((x) => x.ms)), now = useNow(10)
  return (
    <Panel title="One output token" note={`${setOf(r)}. Mean of ${int(r.windows)} windows, ${ago(r.at, now)}`} actions={actions} signal={r.at}>
      <div className={cn("grid gap-x-10 gap-y-6", rows.length && "lg:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]")}>
        <div className="min-w-0">
          <p className="flex flex-wrap items-baseline gap-x-6 gap-y-1">
            <span className="whitespace-nowrap"><Roll className="text-4xl font-semibold tracking-tight">{fixed(token, 1)}</Roll><span className="ml-1.5 text-lg text-fg-2">ms a token</span></span>
            <span className="num text-lg whitespace-nowrap text-fg-2">{fixed(token ? 1000 / token : null, 0)} tokens a second</span>
          </p>
          <p className="num mt-1 text-sm text-fg-3">A window takes {fixed(r.ms, 1)} ms and writes {fixed(r.tokens, 1)} tokens: one of the model's own and the drafts it kept.</p>
          <p className="num mt-3 text-lg text-pretty">{mainPoint(r)}</p>
          {d ? (
            <dl className="mt-4 grid grid-cols-2 gap-x-6 gap-y-3 border-t border-line pt-3 sm:grid-cols-3 xl:grid-cols-5">
              <Fact name="Drafts tried" value={fixed(d.tried, 1)}>a window</Fact>
              <Fact name="Kept" value={fixed(d.kept, 1)}>{percent(d.kept, d.tried)} of them</Fact>
              <Fact name="Thrown away" value={fixed(d.lost, 1)}>{percent(d.lost, d.tried)} of them</Fact>
              <Fact name="Making the drafts" value={`${fixed(d.drafting, 2)} ms`}>a token</Fact>
              {d.without ? <Fact name="Without drafts" value={`${fixed(d.without.ms, 1)} ms`}>a token, {fixed(d.without.times, 1)} times as much</Fact> : null}
            </dl>
          ) : null}
        </div>
        {rows.length ? (
          <div className="min-w-0">
            <h3 className="text-sm font-medium">ms a token, by rows in a window</h3>
            <p className="mb-2 text-sm text-pretty text-fg-3">A window has one row for the model's own token and one for each draft.</p>
            <ul className="grid gap-1.5">
              {rows.map((x) => (
                <li key={x.rows} className="num grid grid-cols-[3.5rem_minmax(0,1fr)_3rem_5.5rem] items-center gap-2 text-sm">
                  <span className="text-fg-2">{x.rows} {x.rows === 1 ? "row" : "rows"}</span>
                  <Bar part={x.ms} of={top} className="bg-ember" />
                  <span className="text-right font-medium">{fixed(x.ms, 1)}</span>
                  <span className="text-right text-fg-3">{int(x.windows)} {x.windows === 1 ? "window" : "windows"}</span>
                </li>
              ))}
            </ul>
          </div>
        ) : null}
      </div>
    </Panel>
  )
}

const Bar = ({ part, of, className }: { part: number; of: number; className: string }) => (
  <span aria-hidden="true" className="block h-2 bg-raised"><i className={cn("grow-in block h-full min-w-px transition-[width] duration-500 ease-(--ease-out)", className)} style={{ width: `${of > 0 ? Math.min(100, (part / of) * 100) : 0}%` }} /></span>
)

/** The lanes, and the steps from the largest to the smallest. */
function Where({ r, per }: { r: ProfileResult; per: Per }) {
  const { path, beside } = split(r.stages), top = Math.max(...r.stages.map((s) => s.ms)), ms = (v: number) => fixed(cost(r, v, per), 2)
  const last = Object.entries(r.wait_for ?? {}).filter(([, v]) => v > 0).sort((a, b) => b[1] - a[1])
  const step = (s: ProfileStage) => (
    <li key={`${s.lane} ${s.id}`} className="grid grid-cols-[minmax(0,1fr)_3.5rem_3rem] items-baseline gap-x-3 py-2">
      <span className="min-w-0"><span className="font-medium">{stageWords(s.id).name}</span><span className="block text-sm text-pretty text-fg-3">{stageWords(s.id).about}
        {s.id === "wait" && last.length ? <span className="num">. Last to come: {last.map(([id, v]) => `${laneName(id, r.lanes)} ${ms(v)}`).join(", ")}</span> : null}</span></span>
      <span className="num text-right font-medium">{ms(s.ms)}</span><span className="num text-right text-fg-3">{percent(s.ms, r.ms)}</span>
      <span className="col-span-3 mt-1"><Bar part={s.ms} of={top} className={fill(s.lane, s.id)} /></span>
    </li>
  )
  return (
    <Panel title="Where the time goes" note={`${perWords(per)}, and the part of the whole`}>
      <div className="grid gap-x-10 gap-y-8 lg:grid-cols-[minmax(0,2fr)_minmax(0,3fr)] lg:grid-rows-[auto_1fr]">
        <div className="min-w-0">
          <h3 className="mb-3 font-medium">Who works, who waits</h3>
          <ul className="grid gap-5">
            {r.lanes.map((l) => {
              const free = idle(r, l), name = laneName(l.id, r.lanes)
              return (
                <li key={l.id} className="min-w-0">
                  <p className="flex flex-wrap items-baseline gap-x-2"><span className="font-medium">{name}</span>{l.name !== name ? <span className="text-sm text-fg-3">{l.name}</span> : null}</p>
                  <Meter className="my-1.5 h-3 rounded-none" total={r.ms} label={`${name}: works ${percent(l.busy, r.ms)}, waits ${percent(l.wait, r.ms)}, idle ${percent(free, r.ms)}`}
                    parts={[{ label: "works", value: l.busy, className: fill(l.id) }, { label: "waits", value: l.wait, className: STRIPES }]} />
                  <p className="num flex flex-wrap gap-x-4 text-sm text-fg-2">
                    <span>works {ms(l.busy)} <span className="text-fg-3">{percent(l.busy, r.ms)}</span></span>
                    {l.wait > 0 ? <span>waits {ms(l.wait)} <span className="text-fg-3">{percent(l.wait, r.ms)}</span></span> : null}
                    <span>idle {ms(free)} <span className="text-fg-3">{percent(free, r.ms)}</span></span>
                  </p>
                  {isNum(l.reads) || isNum(l.mib) ? <p className="num text-sm text-fg-3">{fixed(cost(r, l.reads, per), 1)} reads, {fixed(cost(r, l.mib, per), 2)} MiB of the n-gram table</p> : null}
                  {isNum(l.copies_mib) ? <p className="num text-sm text-pretty text-fg-3">{fixed(cost(r, l.copies_mib, per), 2)} MiB of 2-bit copies read in the background, not in the bar</p> : null}
                </li>
              )
            })}
          </ul>
        </div>
        <div className="min-w-0 lg:col-start-2 lg:row-span-2 lg:row-start-1">
          <h3 className="font-medium">One after the other</h3>
          <p className="num text-sm text-pretty text-fg-3">These steps follow one another and add up to {ms(r.ms)} ms: this is what {per === "token" ? "a token" : "a window"} waits for.</p>
          <ul className="divide-y divide-line">{path.map(step)}</ul>
        </div>
        {beside.length ? (
          <div className="min-w-0">
            <h3 className="font-medium">Beside them</h3>
            <p className="text-sm text-pretty text-fg-3">This goes on at the same time as the steps of the main card, so it is not in their sum. It costs time only where the main card has to wait for it.</p>
            <ul className="divide-y divide-line">{beside.map(step)}</ul>
          </div>
        ) : null}
      </div>
    </Panel>
  )
}

const UP = 120, DOWN = 56
/** A column a layer: upwards what follows one another on the main card, downwards what the second card and the CPU do meanwhile, all on one scale. */
function Layers({ r, per, onPick }: { r: ProfileResult; per: Per; onPick?(layer: number): void }) {
  const [here, setHere] = useState(0), list = useRef<HTMLDivElement>(null), ms = (v: number) => fixed(cost(r, v, per), 2)
  const { scale, slowest, kinds } = useMemo(() => {
    const all = r.layers.map(layerMs), up = Math.max(...all), down = Math.max(...r.layers.flatMap((l) => [l.experts1, l.cpu]))
    return { scale: Math.min(UP / (up || 1), DOWN / (down || 1)), slowest: all.indexOf(up), kinds: [...new Set(r.layers.map((l) => l.kind))].map((k) => { const of = all.filter((_, i) => r.layers[i].kind === k); return { k, n: of.length, mean: of.reduce((a, b) => a + b, 0) / of.length } }) }
  }, [r.layers])
  const says = (l: ProfileResult["layers"][number], i: number) => `Layer ${i}, ${kindWord(l.kind)}: ${ms(layerMs(l))} ms\n${LAYER_PARTS.map((k) => `${stageWords(k).short} ${ms(l[k])}`).join("\n")}\nMeanwhile: second card ${ms(l.experts1)}, CPU ${ms(l.cpu)}`
  const key = (e: KeyboardEvent) => {
    const to = { ArrowLeft: here - 1, ArrowRight: here + 1, Home: 0, End: r.layers.length - 1 }[e.key]
    if (to === undefined || !r.layers[to]) return
    e.preventDefault()
    setHere(to)
    list.current?.querySelectorAll("button")[to]?.focus()
  }
  return (
    <Panel title="By layer" note={perWords(per)}>
      <p className="num mb-3 text-sm text-pretty text-fg-2">Layer {slowest} takes the longest: {ms(layerMs(r.layers[slowest]))} ms. {kinds.map((x) => `${x.n} ${kindWord(x.k)} layers take ${ms(x.mean)} ms each`).join(", ")}.</p>
      <div ref={list} role="group" aria-label="Layers" className="flex gap-px sm:gap-1" onKeyDown={key}>
        {r.layers.map((l, i) => (
          <Tip key={i} label={says(l, i)}>
            <button type="button" tabIndex={i === here ? 0 : -1} aria-label={says(l, i)} aria-disabled={!onPick} onFocus={() => setHere(i)} onClick={() => onPick?.(i)} className="group min-w-0 flex-1 hover:bg-hover">
              <span className="flex flex-col-reverse" style={{ height: UP }}>{LAYER_PARTS.map((k) => <i key={k} className={cn("block w-full", PARTS[k])} style={{ height: l[k] * scale }} />)}</span>
              <span className={cn("block h-1.5 border-y border-surface", l.kind === "attention" ? "bg-fg-2" : "bg-line")} />
              <span className="flex items-start" style={{ height: DOWN }}><i className="w-1/2 bg-gpu1" style={{ height: l.experts1 * scale }} /><i className="w-1/2 bg-ram" style={{ height: l.cpu * scale }} /></span>
              <span className="num relative block h-4 text-xs text-fg-3">{i % 8 === 0 || i === r.layers.length - 1 ? <span className="absolute left-1/2 -translate-x-1/2">{i}</span> : null}</span>
            </button>
          </Tip>
        ))}
      </div>
      <div className="mt-3 grid gap-1">
        <Legend items={LAYER_PARTS.map((k) => ({ label: k === "wait" ? "Waiting" : stageWords(k).name, className: PARTS[k] }))} />
        <Legend items={[{ label: "Second card, meanwhile", className: "bg-gpu1" }, { label: "CPU, meanwhile", className: "bg-ram" }, { label: "Attention layer", className: "bg-fg-2" }]} />
      </div>
      {onPick ? <p className="mt-2 text-sm text-fg-3">Press a layer to see it in the moving window.</p> : null}
    </Panel>
  )
}

/** This result against an earlier one of this browser. */
function Compare({ r, per, others, was, onPick }: { r: ProfileResult; per: Per; others: ProfileResult[]; was?: ProfileResult; onPick(at: string): void }) {
  const c = was ? compare(r, was, per) : null, most = c ? Math.max(0.01, ...[...c.lanes, ...c.stages].map((x) => Math.abs(x.diff ?? 0))) : 1
  const row = (x: Change, bold = false) => {
    const d = x.diff ?? 0, small = Math.max(0.005, (c?.total.was ?? 0) * 0.005), tone = Math.abs(d) < small ? "text-fg-3" : bold || !x.name.endsWith(", works") ? (d > 0 ? "text-warn" : "text-ok") : "text-fg"
    return (
      <tr key={x.key} className={bold ? "font-medium" : undefined}>
        <th scope="row" className={cn("py-1.5 pr-3 text-left", bold ? "font-medium" : "font-normal")}><i aria-hidden="true" className={cn("mr-2 inline-block size-2", x.lane ? fill(x.lane, x.key.split(" ")[1]) : "bg-fg")} />{x.name}</th>
        <td className="num py-1.5 pr-3 text-right text-fg-2">{fixed(x.was, 2)}</td><td className="num py-1.5 pr-3 text-right">{fixed(x.now, 2)}</td>
        <td className={cn("num py-1.5 text-right font-medium", tone)}>{signedMs(x.diff)}</td>
        <td aria-hidden="true" className="w-1/4 pl-4 max-sm:hidden"><span className="relative block h-2 bg-raised">{bold ? null : <i className={cn("absolute inset-y-0", d > 0 ? "left-1/2" : "right-1/2", tone === "text-warn" ? "bg-warn" : tone === "text-ok" ? "bg-ok" : "bg-fg-3")} style={{ width: `${(Math.abs(d) / most) * 50}%` }} />}<i className="absolute inset-y-0 left-1/2 w-px bg-line-strong" /></span></td>
      </tr>
    )
  }
  const part = (title: string, rows: Change[]) => (
    <tbody className="divide-y divide-line"><tr><th scope="colgroup" colSpan={5} className="pt-4 pb-1 text-left font-medium text-fg-3">{title}</th></tr>{rows.map((x) => row(x))}</tbody>
  )
  return (
    <Panel title="Compare" note={perWords(per)} actions={others.length ? (
      <Select aria-label="Compare with" className="w-80 max-w-[calc(100vw-4rem)]" value={was ? String(was.at) : ""} onChange={onPick}
        options={[{ value: "", title: "Nothing" }, ...others.map((o) => ({ value: String(o.at), title: `${when(o)}, ${inShort(o)}`, about: `${setOf(o)}, ${o.windows} windows` }))]} />
    ) : undefined}>
      {!others.length ? <Empty title="Nothing to compare with yet">This browser keeps the last {KEEP} results. Measure once more, for example with another alias or after a change.</Empty>
        : !was || !c ? <p className="text-sm text-fg-3">Choose an earlier result to see what changed since then.</p> : (
          <>
            <p className="mb-2 text-sm text-pretty text-fg-2">Before: {setOf(was)}, {when(was)}, {int(was.windows)} windows. Different replies differ by themselves: the same test prompt gives the fairest comparison.</p>
            <table className="w-full text-sm">
              <thead className="text-fg-3"><tr className="border-b border-line"><th scope="col" className="py-1.5 text-left font-normal"><span className="sr-only">Part</span></th><th scope="col" className="py-1.5 pr-3 text-right font-normal">Before</th><th scope="col" className="py-1.5 pr-3 text-right font-normal">Now</th><th scope="col" className="py-1.5 text-right font-normal">Change</th><th className="max-sm:hidden" /></tr></thead>
              <tbody>{row(c.total, true)}</tbody>
              {part("Lanes", c.lanes)}
              {part("Steps, the largest change first", c.stages)}
            </table>
          </>
        )}
    </Panel>
  )
}
