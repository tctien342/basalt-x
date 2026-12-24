import { useEffect, useState, useSyncExternalStore } from "react"
import { IconPlayerPlay, IconShare } from "@tabler/icons-react"
import { cn } from "cn"

import { readSpeed, useEngine, type Frame } from "@/app/engine"
import { Outcome, Progress, Roll } from "@/components/motion"
import { Status } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Confirm } from "@/components/ui/overlay"
import { Empty, ErrorNote, Panel, Skeleton } from "@/components/ui/panel"
import { TimeChart } from "@/components/ui/chart"
import { last60, readAll } from "@/features/overview/readings"
import { ago, fixed, int, isNum, tokens } from "@/lib/format"
import { bench, FIXTURES, ORDER, type Fixture, type Result, type Step } from "./bench"
import { benchCard, type CardData } from "./card"
import { bests, rig } from "./rig"
import { ShareImage } from "./share"

type State = ReturnType<typeof bench.snapshot>

export default function BenchmarkView() {
  const { frame, live } = useEngine(), state = useSyncExternalStore(bench.subscribe, bench.snapshot)
  const [card, setCard] = useState<CardData | null>(null)
  // our own run is one request; anything more is someone else's
  const traffic = !!frame && (rig(frame).others > 1 || (frame.live.queued ?? 0) > 0)
  useEffect(() => { if (state.running && traffic) bench.noteTraffic() }, [state.running, traffic])

  return (
    <div className="grid gap-4">
      {frame ? <Runner frame={frame} live={live} state={state} onShare={setCard} /> : <Skeleton className="h-72" />}
      {frame ? <Since frame={frame} onShare={setCard} /> : null}
      <ShareImage card={card} onClose={() => setCard(null)} />
    </div>
  )
}

/** The four prompts side by side: what each is, how it goes, what came out. One place for one figure, before, during and after. */
function Runner({ frame, live, state, onShare }: { frame: Frame; live: boolean; state: State; onShare(c: CardData): void }) {
  const { reads: slotReads } = useEngine(), r = rig(frame), [ask, setAsk] = useState(false), { last, running } = state, done = ORDER.filter((id) => state.steps?.[id].state === "done").length
  const run = () => void bench.start({ model: r.model, gpu: r.gpu, cpu: r.cpu, build: r.build }, r.others > 0)
  // while it runs the last result is what the new figures are held against
  const lanes = ORDER.map((id) => {
    const step = running ? state.steps?.[id] : undefined
    return { id, step, row: step ? (step.state === "done" ? step.row : undefined) : last?.rows[id], before: (running ? last : state.previous)?.rows[id] }
  })
  const old = running ? last : state.previous
  // the three writing prompts share a scale; reading is another measure and has its own
  const top = (id: Fixture) => Math.max(1, ...lanes.filter((l) => (l.id === "prefill") === (id === "prefill")).flatMap((l) => [l.row?.tps ?? 0, l.before?.tps ?? 0]))
  const now = running ? ORDER.find((id) => state.steps?.[id].state === "running") : undefined, h = frame.history, reads = now === "prefill"
  return (
    <Panel title="Benchmark" signal={running ? now ?? "between" : last?.at ?? 0} light={now ? (reads ? "var(--read)" : "var(--ember)") : "var(--ok)"}
      note={running ? <span role="status">Step {Math.min(ORDER.length, done + 1)} of {ORDER.length}. You can leave this page; the run goes on.</span> : last ? `${last.model}, ${ago(last.at / 1000)}` : r.ready ? `${r.model}${r.gpu ? ` on ${r.gpu}` : ""}` : undefined}
      actions={<>
        {last && !running ? <Button onClick={() => onShare(benchCard(last))}><IconShare />Share image</Button> : null}
        {running ? <Button onClick={() => bench.cancel()}>Cancel</Button> : <Button variant="primary" disabled={!r.ready || !live} onClick={() => (r.others > 0 ? setAsk(true) : run())}><IconPlayerPlay />{last ? "Run again" : "Run benchmark"}</Button>}
      </>}>
      {last || running ? null : <p className="max-w-200 text-pretty text-fg-2">Runs four fixed prompts against the loaded model, one after the other, with thinking off. It writes up to about 10,500 tokens and usually takes about a minute. Run it on a quiet engine to compare results.</p>}
      <div className="grid gap-1 text-sm empty:hidden">
        {r.ready ? null : <p className="text-fg-2">No model is loaded and awake. Load or wake one under Control.</p>}
        {!running && r.others > 0 ? <p><Status tone="warn" className="items-baseline whitespace-normal">{r.others} {r.others === 1 ? "request is" : "requests are"} running or waiting. Results will be lower than on a quiet engine, and those requests will slow down.</Status></p> : null}
        {last?.shared && !running ? <p><Status tone="warn" className="items-baseline whitespace-normal">Measured while other requests were running.</Status></p> : null}
        {state.note ? <ErrorNote>{state.note}</ErrorNote> : null}
      </div>
      <ol className="mt-4 grid gap-px border-y border-line bg-line sm:grid-cols-2 xl:grid-cols-4">
        {lanes.map((l) => <Lane key={l.id} {...l} top={top(l.id)} frame={frame} run={last?.at ?? 0} />)}
      </ol>
      {now ? (
        <div className="unfold"><div className="min-w-0 pt-4">
          <p className="mb-2 text-sm text-fg-2">{reads ? "Reading" : "Writing"} over the last minute, tok/s</p>
          <TimeChart height={150} label={`${reads ? "Reading" : "Writing"} speed over the last minute`} format={(v) => `${int(v)} tok/s`}
            series={[{ label: reads ? "Reading" : "Writing", color: reads ? "var(--read)" : "var(--ember)", values: reads ? readAll(h?.prefill_tok_s_mean, slotReads) : last60(h?.tok_s) }]} />
        </div></div>
      ) : null}
      {old && lanes.some((l) => l.row) ? <p className="mt-3 text-sm text-fg-3">“Before”, the upright mark, is the run of {ago(old.at / 1000)}{old.model === (running ? r.model : last?.model) ? "" : ` on ${old.model}`}{old.shared ? ", measured on a busy engine" : ""}. The result stays in this browser tab until you close it.</p> : null}
      {lanes.some((l) => l.row?.est) ? <p className="mt-1 text-sm text-fg-3">The server sent no timings for some steps: those rates come from the wall clock.</p> : null}
      <Confirm open={ask} onOpenChange={setAsk} title="Run while the engine is busy?" action="Run benchmark" danger={false} onConfirm={run}
        description={`${r.others} ${r.others === 1 ? "request is" : "requests are"} running or waiting. They will slow down, and the result will be marked as measured on a busy engine.`} />
    </Panel>
  )
}

function Lane({ id, step, row, before, top, frame, run }: { id: Fixture; step?: Step; row?: Result["rows"][Fixture]; before?: Result["rows"][Fixture]; top: number; frame: Frame; run: number }) {
  const reads = id === "prefill", digits = reads ? 0 : 1, on = step?.state === "running", color = reads ? "bg-read" : "bg-ember"
  // With others at work nobody can tell which slot is the run's own.
  const working = (frame.slots ?? []).filter((s) => s.is_processing), slot = working.length === 1 ? working[0] : undefined
  const made = reads ? slot?.prefill_done : slot?.generated, all = reads ? slot?.prompt_tokens : slot?.max_tokens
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
      <p className="num text-sm text-fg-3">{on ? (isNum(made) && isNum(all) ? `${int(made)} tokens ${reads ? "read of" : "written of at most"} ${int(all)}` : working.length > 1 ? `The speed of all ${working.length} requests at work, this one among them` : "Waiting for the first tokens")
        : row ? `${int(row.n)} tokens ${reads ? "read" : "written"}${row.acc != null ? `, ${fixed(row.acc, 0)}% of guesses kept` : ""}` : "Not measured yet"}</p>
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
