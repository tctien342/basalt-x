import { useEffect, useState, useSyncExternalStore } from "react"
import { IconPlayerPlay, IconShare, IconTrash } from "@tabler/icons-react"
import { cn } from "cn"

import { api } from "@/api/client"
import { readSpeed, useEngine, type Frame } from "@/app/engine"
import { Outcome, Progress, Roll } from "@/components/motion"
import { Status } from "@/components/ui/badge"
import { Button, IconButton } from "@/components/ui/button"
import { Confirm } from "@/components/ui/overlay"
import { Empty, ErrorNote, Panel, Skeleton } from "@/components/ui/panel"
import { TimeChart } from "@/components/ui/chart"
import { Segmented } from "@/components/ui/segmented"
import { Select, SelectMany } from "@/components/ui/select"
import type { AliasesData } from "@/features/models/domain"
import { last60, readAll } from "@/features/overview/readings"
import { ago, aliasName, fixed, int, isNum, tokens } from "@/lib/format"
import { usePoll } from "@/lib/usePoll"
import { atOnce, bench, before, FIXTURES, highest, newest, ORDER, PARALLEL, type Fixture, type Result, type Step } from "./bench"
import { benchCard, type CardData } from "./card"
import { bests, rig } from "./rig"
import { setupOf } from "./setup-of"
import { ShareImage } from "./share"

type State = ReturnType<typeof bench.snapshot>

export default function BenchmarkView() {
  const { frame, live } = useEngine(), state = useSyncExternalStore(bench.subscribe, bench.snapshot)
  const [card, setCard] = useState<CardData | null>(null), [picked, setPicked] = useState<Result | null>(null)
  useEffect(() => { void bench.load() }, [])
  // anything more than our own requests is someone else's
  const traffic = !!frame && (rig(frame).others > state.parallel || (state.parallel === 1 && (frame.live.queued ?? 0) > 0))
  useEffect(() => { if (state.running && traffic) bench.noteTraffic() }, [state.running, state.at, traffic])

  return (
    <div className="grid gap-4">
      <div id="benchmark" className="min-w-0 scroll-mt-4">{frame ? <Runner frame={frame} live={live} state={state} shown={(picked && state.runs?.includes(picked) ? picked : state.runs?.[0]) ?? null} onRun={() => setPicked(null)} onShare={setCard} /> : <Skeleton className="h-72" />}</div>
      <Past state={state} base={frame?.engine.model} shown={picked && state.runs?.includes(picked) ? picked : state.runs?.[0]} onShow={(r) => { setPicked(r); document.getElementById("benchmark")?.scrollIntoView({ block: "start", behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" }) }} />
      {frame ? <Since frame={frame} onShare={setCard} /> : null}
      <ShareImage card={card} onClose={() => setCard(null)} />
    </div>
  )
}

/** The four prompts side by side: what each is, how it goes, what came out. One place for one figure, before, during and after. */
function Runner({ frame, live, state, shown: last, onRun, onShare }: { frame: Frame; live: boolean; state: State; shown: Result | null; onRun(): void; onShare(c: CardData): void }) {
  const { reads: slotReads } = useEngine(), r = rig(frame), [ask, setAsk] = useState(false), { running } = state, done = ORDER.filter((id) => state.steps?.[id].state === "done").length
  const feed = usePoll("models-aliases", async () => (await api.lora.aliases()) as unknown as AliasesData, { intervalMs: 10_000 })
  const served = (feed.data?.aliases ?? []).filter((a) => a.served && (a.status === "live" || a.status === "testing")), [wanted, setWanted] = useState<string[]>([])
  const names = wanted.filter((n) => served.some((a) => a.name === n)), base = feed.data?.base ?? r.model, chosen = names.length ? names : r.model ? [served.some((a) => a.name === base) ? base : r.model] : []
  const options = served.map((a) => ({ value: a.name, title: a.name === base ? `${aliasName(a.name, r.model)} (the model itself)` : aliasName(a.name, r.model), about: setupOf(a, feed.data).join(", ") || "As the engine is set" }))
  // the slot for checks and decisions takes no chat
  const slots = (frame.slots ?? []).filter((s) => !s.system).length, [picked, setPicked] = useState("1"), counts = PARALLEL.filter((n) => n === 1 || n <= slots), at = running ? state.parallel : Math.min(Number(picked), counts.at(-1)!)
  const plan = state.plans[state.at], many = state.plans.length > 1
  const run = () => { onRun(); void bench.start({ gpu: r.gpu, cpu: r.cpu, build: r.build }, chosen.map((model) => ({ model, setup: setupOf(served.find((a) => a.name === model), feed.data) })), r.others > 0, at) }
  // while it runs the alias's newest result is what the new figures are held against
  const runs = state.runs ?? [], old = running ? runs.find((x) => x.model === plan?.model && atOnce(x) === state.parallel) : last ? before(runs, last) : undefined
  const lanes = ORDER.map((id) => {
    const step = running ? state.steps?.[id] : undefined
    return { id, step, row: step ? (step.state === "done" ? step.row : undefined) : last?.rows[id], before: old?.rows[id] }
  })
  // the three writing prompts share a scale; reading is another measure and has its own
  const top = (id: Fixture) => Math.max(1, ...lanes.filter((l) => (l.id === "prefill") === (id === "prefill")).flatMap((l) => [l.row?.tps ?? 0, l.before?.tps ?? 0]))
  const now = running ? ORDER.find((id) => state.steps?.[id].state === "running") : undefined, h = frame.history, reads = now === "prefill"
  return (
    <Panel title="Benchmark" signal={running ? `${state.at} ${now ?? "between"}` : last?.at ?? 0} light={now ? (reads ? "var(--read)" : "var(--ember)") : "var(--ok)"}
      note={running ? <span role="status">{aliasName(plan?.model, r.model)}{many ? `, alias ${state.at + 1} of ${state.plans.length}` : ""}, {now || done ? `step ${Math.min(ORDER.length, done + 1)} of ${ORDER.length}` : "getting ready"}. You can leave this page; the run goes on.</span> : last ? `${aliasName(last.model, r.model)}${atOnce(last) > 1 ? `, ${atOnce(last)} requests at once` : ""}, ${ago(last.at)}` : undefined}
      actions={<>
        {last && !running ? <Button onClick={() => onShare(benchCard(last))}><IconShare />Share image</Button> : null}
        {running ? <Button onClick={() => bench.cancel()}>Cancel</Button> : <Button variant="primary" disabled={!r.ready || !live || !chosen.length} onClick={() => (r.others > 0 ? setAsk(true) : run())}><IconPlayerPlay />{chosen.length > 1 ? `Measure ${chosen.length} aliases` : "Run benchmark"}</Button>}
      </>}>
      <div className="grid gap-x-6 gap-y-2 md:grid-cols-[minmax(0,22rem)_minmax(0,1fr)] md:items-end">
        <div className="min-w-0">
          <label htmlFor="bench-aliases" className="mb-1 block text-sm font-medium">Aliases to measure</label>
          <SelectMany id="bench-aliases" className="w-full" disabled={running || !options.length} value={running ? state.plans.map((p) => p.model) : chosen} onChange={setWanted}
            options={options.length ? options : chosen.map((c) => ({ value: c, title: aliasName(c, r.model) }))} placeholder="No alias" />
        </div>
        <div className="flex flex-wrap items-end gap-x-4 gap-y-2">
        <div>
          <span className="mb-1 block text-sm font-medium">Requests at once</span>
          <Segmented label="Requests at once" className="h-9 items-center" value={String(at)} onChange={(v) => { if (!running) setPicked(v) }} options={counts.map((n) => ({ value: String(n), label: `${n}x` }))} />
        </div>
        <p className="min-w-60 flex-1 text-sm text-pretty text-fg-3">Four fixed prompts each, one alias after the other, with thinking off: up to about {int(10_500 * at)} tokens an alias.{at > 1 ? ` Each prompt is sent ${at} times at once; the figure is the speed of all ${at}.` : ""} Each alias answers with its own instructions and adapters. Use a quiet engine to compare them.</p>
        </div>
      </div>
      <div className="mt-3 grid gap-1 text-sm empty:hidden">
        {feed.error && !feed.data ? <ErrorNote>The aliases could not be read, so only the loaded model can be measured.</ErrorNote> : null}
        {r.ready ? null : <p className="text-fg-2">No model is loaded and awake. Load or wake one under Control.</p>}
        {!running && r.others > 0 ? <p><Status tone="warn" className="items-baseline whitespace-normal">{r.others} {r.others === 1 ? "request is" : "requests are"} running or waiting. Results will be lower than on a quiet engine, and those requests will slow down.</Status></p> : null}
        {last?.shared && !running ? <p><Status tone="warn" className="items-baseline whitespace-normal">Measured while other requests were running.</Status></p> : null}
        {state.note ? <ErrorNote>{state.note}</ErrorNote> : null}
      </div>
      <ol className="mt-4 grid gap-px border-y border-line bg-line sm:grid-cols-2 xl:grid-cols-4">
        {lanes.map((l) => <Lane key={l.id} {...l} top={top(l.id)} frame={frame} run={last?.at ?? 0} own={state.parallel} />)}
      </ol>
      {now ? (
        <div className="unfold"><div className="min-w-0 pt-4">
          <p className="mb-2 text-sm text-fg-2">{reads ? "Reading" : "Writing"} over the last minute, tok/s</p>
          <TimeChart height={150} label={`${reads ? "Reading" : "Writing"} speed over the last minute`} format={(v) => `${int(v)} tok/s`}
            series={[{ label: reads ? "Reading" : "Writing", color: reads ? "var(--read)" : "var(--ember)", values: reads ? readAll(h?.prefill_tok_s_mean, slotReads) : last60(h?.tok_s) }]} />
        </div></div>
      ) : null}
      {!running && last?.setup.length ? <p className="mt-3 text-sm text-pretty text-fg-2">Set for {aliasName(last.model, r.model)} then: {last.setup.join(", ")}.</p> : null}
      {old && lanes.some((l) => l.row) ? <p className="mt-1 text-sm text-fg-3">“Before”, the upright mark, is this alias's run of {ago(old.at)}{old.shared ? ", measured on a busy engine" : ""}.</p> : null}
      {lanes.some((l) => l.row?.est) ? <p className="mt-1 text-sm text-fg-3">The server sent no timings for some steps: those rates come from the wall clock.</p> : null}
      <Confirm open={ask} onOpenChange={setAsk} title="Run while the engine is busy?" action="Run benchmark" danger={false} onConfirm={run}
        description={`${r.others} ${r.others === 1 ? "request is" : "requests are"} running or waiting. They will slow down, and the result will be marked as measured on a busy engine.`} />
    </Panel>
  )
}

const DAY = new Intl.DateTimeFormat("en-GB", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" }), PAGE = 20

/** Every kept run, or the newest of each alias side by side. A press shows a run in the lanes above. */
function Past({ state, base, shown, onShow }: { state: State; base?: string | null; shown?: Result; onShow(r: Result): void }) {
  const [view, setView] = useState<"all" | "aliases">("all"), [alias, setAlias] = useState(""), [most, setMost] = useState(PAGE), [gone, setGone] = useState<Result | null>(null)
  const runs = state.runs ?? [], packs = new Set(runs.map((r) => r.pack)).size, names = [...new Set(runs.map((r) => r.model))], only = names.includes(alias) ? alias : ""
  const found = view === "aliases" ? newest(runs) : only ? runs.filter((r) => r.model === only) : runs, rows = found.slice(0, most), tops = Object.fromEntries(PARALLEL.map((n) => [n, highest(found.filter((r) => atOnce(r) === n))]))
  return (
    <Panel title="Past runs" note={runs.some((r) => r.id !== undefined) ? `${int(runs.filter((r) => r.id !== undefined).length)} kept on the server` : undefined} signal={runs[0]?.at ?? 0}
      actions={names.length > 1 ? <>
        {view === "all" ? <Select aria-label="Runs of" className="w-52 max-w-full" value={only} onChange={(v) => { setAlias(v); setMost(PAGE) }} options={[{ value: "", title: "Every alias" }, ...names.map((n) => ({ value: n, title: aliasName(n, base) }))]} /> : null}
        <Segmented label="Which runs" value={view} onChange={(v) => { setView(v); setMost(PAGE) }} options={[{ value: "all", label: "All runs" }, { value: "aliases", label: "Newest of each alias" }]} />
      </> : undefined}>
      {state.runsError ? <ErrorNote>{state.runsError}</ErrorNote> : null}
      {!state.runs && !state.runsError ? <Skeleton className="h-32" /> : !runs.length ? (state.runsError ? null : <Empty title="No runs yet">Every benchmark is kept here, so that aliases and versions of the engine can be compared.</Empty>) : (
        <div className="min-w-0 overflow-x-auto">
          <table className="w-full min-w-180 text-left text-sm">
            <caption className="pb-2 text-left text-pretty text-fg-3">Tokens a second. A bar's length is the figure's share of the highest in its column, among runs of as many requests at once.{view === "aliases" ? " The fastest conversation comes first." : ""}</caption>
            <thead className="text-fg-3"><tr className="border-b border-line">
              <th scope="col" className="py-1.5 pr-4 pl-2 font-normal">Alias</th>
              {ORDER.map((id) => <th key={id} scope="col" className="w-1/7 py-1.5 pr-4 font-normal">{FIXTURES[id].label}</th>)}
              <th scope="col" className="w-9"><span className="sr-only">Delete</span></th>
            </tr></thead>
            <tbody className="divide-y divide-line">
              {rows.map((r) => (
                <tr key={r.id ?? r.at} className={cn("transition-colors", r === shown ? "bg-raised" : "hover:bg-raised/60")}>
                  <th scope="row" className="py-2 pr-4 pl-2 font-normal">
                    <button type="button" aria-pressed={r === shown} disabled={state.running} title="Show this run above" onClick={() => onShow(r)} className="text-left font-medium [overflow-wrap:anywhere] enabled:hover:underline">{aliasName(r.model, base)}</button>
                    <span className="num block text-fg-3">{DAY.format(r.at * 1000)}{r.build ? `, ${r.build}` : ""}</span>
                    {packs > 1 && r.pack ? <span className="block break-all text-fg-3">{r.pack}</span> : null}
                    {r.setup?.length ? <span className="block max-w-120 text-pretty text-fg-3">{r.setup.join(", ")}</span> : null}
                    {atOnce(r) > 1 ? <span className="block text-fg-2">{atOnce(r)} requests at once</span> : null}
                    {r.shared ? <Status tone="warn">Busy engine</Status> : null}
                  </th>
                  {ORDER.map((id) => (
                    <td key={id} className="num py-2 pr-4 align-top">
                      <span className="font-medium">{fixed(r.rows[id].tps, id === "prefill" ? 0 : 1)}</span>{r.rows[id].each ? <span className="text-fg-3"> ({fixed(r.rows[id].each, id === "prefill" ? 0 : 1)} each)</span> : null}
                      <span aria-hidden="true" className="mt-1 block h-1 bg-line"><i className={cn("block h-full", id === "prefill" ? "bg-read" : "bg-ember")} style={{ width: `${(r.rows[id].tps / tops[atOnce(r)][id]) * 100}%` }} /></span>
                    </td>
                  ))}
                  <td className="py-1.5 align-top"><IconButton size="sm" label={`Delete the run of ${aliasName(r.model, base)}, ${DAY.format(r.at * 1000)}`} onClick={() => setGone(r)}><IconTrash /></IconButton></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {found.length > most ? <Button className="mt-3" onClick={() => setMost(most + PAGE)}>Show {int(Math.min(PAGE, found.length - most))} more</Button> : null}
      <Confirm open={!!gone} onOpenChange={(o) => { if (!o) setGone(null) }} title="Delete this run?" action="Delete run" onConfirm={() => (gone ? bench.remove(gone) : undefined)}
        description={gone ? `The figures of ${aliasName(gone.model, base)} from ${DAY.format(gone.at * 1000)} are removed for every browser.` : ""} />
    </Panel>
  )
}

function Lane({ id, step, row, before, top, frame, run, own }: { id: Fixture; step?: Step; row?: Result["rows"][Fixture]; before?: Result["rows"][Fixture]; top: number; frame: Frame; run: number; /** Requests at once of the run at work. */ own: number }) {
  const reads = id === "prefill", digits = reads ? 0 : 1, on = step?.state === "running", color = reads ? "bg-read" : "bg-ember"
  // With others at work nobody can tell which slots are the run's own.
  const working = (frame.slots ?? []).filter((s) => s.is_processing), mine = working.length === own ? working : []
  const sum = (of: (s: (typeof mine)[number]) => number | null | undefined) => (mine.length && mine.every((s) => isNum(of(s))) ? mine.reduce((n, s) => n + of(s)!, 0) : undefined)
  const made = sum((s) => (reads ? s.prefill_done : s.generated)), all = sum((s) => (reads ? s.prompt_tokens : s.max_tokens))
  const change = row && before?.tps ? ((row.tps - before.tps) / before.tps) * 100 : null
  return (
    <li className={cn("relative flex min-w-0 flex-col p-4 transition-colors duration-500", on ? "bg-raised" : "bg-surface")}>
      <p className="flex items-center gap-2 font-medium"><i aria-hidden="true" className={cn("size-2 rounded-xs", color)} />{FIXTURES[id].label}
        <span className="ml-auto text-sm font-normal text-fg-3">{on ? <Seconds since={step.since} /> : step?.state === "waiting" ? "Waiting" : step?.state === "done" ? <Outcome ok /> : null}</span></p>
      <p className="flex-1 text-sm text-pretty text-fg-3">{FIXTURES[id].about}</p>
      <p className={cn("num mt-5 text-4xl font-semibold tracking-tight transition-colors duration-500", on ? (reads ? "text-read" : "text-ember") : row ? "text-fg" : "text-fg-3")}>
        <Roll>{on ? fixed(working.length ? (reads ? readSpeed(frame) : frame.live.tok_s) : null, digits) : fixed(row?.tps, digits)}</Roll><span className="ml-1.5 text-base font-normal tracking-normal text-fg-3">{on ? "tok/s now" : "tok/s"}</span>
      </p>
      <div className="mt-3 mb-2 h-2">
        {on ? <Progress value={isNum(made) && isNum(all) && all > 0 ? made / all : null} label={`${FIXTURES[id].label}, how far`} className={color} /> : (
          <div aria-hidden="true" className="relative h-2 bg-raised">
            {row ? <i key={step ? "now" : run} className={cn("grow-in block h-full", color)} style={{ width: `${(row.tps / top) * 100}%` }} /> : null}
            {before ? <i className="arrive absolute -top-1 h-4 w-0.5 bg-fg" style={{ left: `calc(${(before.tps / top) * 100}% - 1px)` }} title="The run before" /> : null}
          </div>
        )}
      </div>
      <p className="num text-sm text-fg-3">{on ? (isNum(made) && isNum(all) ? `${int(made)} tokens ${reads ? "read of" : "written of at most"} ${int(all)}` : working.length > own ? `The speed of all ${working.length} requests at work, this run among them` : "Waiting for the first tokens")
        : row ? `${int(row.n)} tokens ${reads ? "read" : "written"}${row.each ? `, ${fixed(row.each, digits)} tok/s each` : ""}${row.acc != null ? `, ${fixed(row.acc, 0)}% of guesses kept` : ""}` : "Not measured yet"}</p>
      {before ? <p className="num text-sm text-fg-2">Before: {fixed(before.tps, digits)}{change === null ? "" : <span className={Math.abs(change) < 1 ? undefined : change > 0 ? "text-ok" : "text-warn"}> ({change >= 0 ? "+" : "−"}{Math.abs(change).toFixed(1)}%)</span>}</p> : null}
    </li>
  )
}

function Seconds({ since }: { since: number }) {
  const [now, setNow] = useState(() => performance.now())
  useEffect(() => { const t = setInterval(() => setNow(performance.now()), 200); return () => clearInterval(t) }, [])
  return <span className="num w-12 text-right text-fg-3">{(Math.max(0, now - since) / 1000).toFixed(1)} s</span>
}

/** Best speeds over all requests since the engine started. */
function Since({ frame, onShare }: { frame: Frame; onShare(c: CardData): void }) {
  const b = bests(frame), r = rig(frame)
  const rows = [
    { label: "Writing", best: b.decode, digits: 1, note: (n: number) => `${tokens(n)} token answer`, color: "bg-ember" },
    { label: "Prompt reading", best: b.prefill, digits: 0, note: (n: number) => `${tokens(n)} tokens read`, color: "bg-read" },
  ]
  const share = () => onShare({
    title: "Best so far", model: frame.engine.model ?? r.model, gpu: r.gpu, cpu: r.cpu, build: r.build, at: Date.now(),
    figures: rows.map((x) => ({ label: x.label, value: fixed(x.best?.rate, x.digits), reading: x.color === "bg-read" })),
  })
  const any = !!(b.decode || b.prefill)
  return (
    <Panel title="Best since the engine started" note="From real requests" actions={any ? <Button size="sm" onClick={share}><IconShare />Share image</Button> : undefined}>
      {!any ? <Empty title="No speeds measured yet">They appear after the first requests.</Empty> : (
        <dl className="grid grid-cols-2 gap-x-6">
          {rows.map((x) => (
            <div key={x.label} className="min-w-0">
              <dt className="text-sm text-fg-2"><i aria-hidden="true" className={cn("mr-2 inline-block size-2 rounded-xs", x.color)} />{x.label}</dt>
              <dd className="num mt-1 text-3xl font-semibold tracking-tight"><Roll>{fixed(x.best?.rate, x.digits)}</Roll><span className="ml-1.5 text-base font-normal tracking-normal text-fg-3">tok/s</span></dd>
              <dd className="text-sm text-fg-3">{x.best ? [x.best.tokens === null ? "" : x.note(x.best.tokens), x.best.time === null ? "" : ago(x.best.time), x.best.recent ? "fastest of the recent requests" : ""].filter(Boolean).join(", ") : "Not measured yet"}</dd>
            </div>
          ))}
        </dl>
      )}
    </Panel>
  )
}
