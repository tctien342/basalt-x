import { useEffect, useState, useSyncExternalStore } from "react"
import { IconGauge, IconPlayerPlay, IconShare } from "@tabler/icons-react"
import { cn } from "cn"

import { useEngine, type Frame } from "@/app/engine"
import { Outcome, Progress, Roll } from "@/components/motion"
import { Status } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Confirm } from "@/components/ui/overlay"
import { Empty, ErrorNote, Panel, Skeleton } from "@/components/ui/panel"
import { TimeChart } from "@/components/ui/chart"
import { last60 } from "@/features/overview/readings"
import { ago, fixed, int, isNum, tokens } from "@/lib/format"
import { bench, FIXTURES, ORDER, type Fixture, type Result, type Step } from "./bench"
import { benchCard, type CardData } from "./card"
import { bests, rig } from "./rig"
import { ShareImage } from "./share"

export default function BenchmarkView() {
  const { frame, live } = useEngine(), state = useSyncExternalStore(bench.subscribe, bench.snapshot)
  const [card, setCard] = useState<CardData | null>(null)
  // our own run is one request; anything more is someone else's
  const traffic = !!frame && (rig(frame).others > 1 || (frame.live.queued ?? 0) > 0)
  useEffect(() => { if (state.running && traffic) bench.noteTraffic() }, [state.running, traffic])

  return (
    <div className="grid items-start gap-4 xl:grid-cols-[minmax(0,1fr)_minmax(0,1.15fr)]">
      {frame ? <Runner frame={frame} live={live} state={state} /> : <Skeleton className="h-72" />}
      <div className="grid min-w-0 gap-4">
        {frame && state.steps ? <Live frame={frame} steps={state.steps} /> : null}
        <Results last={state.last} previous={state.previous} onShare={setCard} />
        {frame ? <Since frame={frame} onShare={setCard} /> : null}
      </div>
      <ShareImage card={card} onClose={() => setCard(null)} />
    </div>
  )
}

function Runner({ frame, live, state }: { frame: Frame; live: boolean; state: ReturnType<typeof bench.snapshot> }) {
  const r = rig(frame), [ask, setAsk] = useState(false)
  const run = () => void bench.start({ model: r.model, gpu: r.gpu, cpu: r.cpu, build: r.build }, r.others > 0)
  return (
    <Panel title="Benchmark">
      <p className="max-w-160 text-pretty text-fg-2">Runs four fixed prompts against the loaded model, one after the other, with thinking off. It writes up to about 10,500 tokens and usually takes about a minute. Run it on a quiet engine to compare results.</p>
      <p className="mt-2 text-sm text-fg-3">{r.ready ? <><span className="text-fg">{r.model}</span>{r.gpu ? ` on ${r.gpu}` : ""}</> : "No model is loaded and awake. Load or wake one under Control."}</p>
      {!state.running && r.others > 0 ? <p className="mt-3 text-sm"><Status tone="warn" className="items-baseline whitespace-normal">{r.others} {r.others === 1 ? "request is" : "requests are"} running or waiting. Results will be lower than on a quiet engine, and those requests will slow down.</Status></p> : null}
      {state.note ? <div className="mt-3"><ErrorNote>{state.note}</ErrorNote></div> : null}
      <ol className="mt-4 divide-y divide-line border-y border-line">
        {ORDER.map((id) => <StepRow key={id} id={id} step={state.steps?.[id]} />)}
      </ol>
      <div className="mt-4 flex flex-wrap items-center gap-3">
        {state.running
          ? <><Button onClick={() => bench.cancel()}>Cancel</Button><span role="status" className="text-sm text-fg-3">Step {ORDER.filter((id) => state.steps?.[id].state === "done").length + 1} of {ORDER.length}. You can leave this page; the run goes on.</span></>
          : <Button variant="primary" disabled={!r.ready || !live} onClick={() => (r.others > 0 ? setAsk(true) : run())}><IconPlayerPlay />Run benchmark</Button>}
      </div>
      <Confirm open={ask} onOpenChange={setAsk} title="Run while the engine is busy?" action="Run benchmark" danger={false} onConfirm={run}
        description={`${r.others} ${r.others === 1 ? "request is" : "requests are"} running or waiting. They will slow down, and the result will be marked as measured on a busy engine.`} />
    </Panel>
  )
}

/** The step that runs, as it goes: its speed now and over the last minute, and how far it is. */
function Live({ frame, steps }: { frame: Frame; steps: Record<Fixture, Step> }) {
  const at = ORDER.findIndex((id) => steps[id].state === "running"), id = ORDER[Math.max(0, at)], reads = id === "prefill", step = steps[id]
  // With others at work nobody can tell which slot is the run's own.
  const working = (frame.slots ?? []).filter((s) => s.is_processing), slot = working.length === 1 ? working[0] : undefined, h = frame.history, done = reads ? slot?.prefill_done : slot?.generated, all = reads ? slot?.prompt_tokens : slot?.max_tokens
  const rate = reads ? frame.live.prefill_tok_s_mean : frame.live.tok_s
  return (
    <Panel title={FIXTURES[id].label} note={`Step ${at + 1} of ${ORDER.length}`} signal={id} light={reads ? "var(--read)" : "var(--ember)"} actions={step.state === "running" ? <Seconds since={step.since} /> : null}>
      <p className={cn("text-4xl font-semibold tracking-tight transition-colors duration-500", reads ? "text-read" : "text-ember")}><Roll>{fixed(rate, reads ? 0 : 1)}</Roll><span className="ml-2 text-base font-normal tracking-normal text-fg-3">tok/s now</span></p>
      <div className="mt-4"><Progress value={isNum(done) && isNum(all) && all > 0 ? done / all : null} label={`${FIXTURES[id].label}, how far`} className={reads ? "bg-read" : "bg-ember"} /></div>
      <p className="num mt-1.5 text-sm text-fg-3">{isNum(done) && isNum(all) ? `${int(done)} tokens ${reads ? "read of" : "written of at most"} ${int(all)}` : working.length > 1 ? `The speed of all ${working.length} requests at work, this one among them` : "Waiting for the first tokens"}</p>
      <div className="mt-4"><TimeChart height={120} label={`${reads ? "Reading" : "Writing"} speed over the last minute`} format={(v) => `${int(v)} tok/s`}
        series={[{ label: reads ? "Reading" : "Writing", color: reads ? "var(--read)" : "var(--ember)", values: last60(reads ? h?.prefill_tok_s_mean : h?.tok_s) }]} /></div>
    </Panel>
  )
}

function StepRow({ id, step }: { id: Fixture; step?: Step }) {
  return (
    <li className="relative flex items-center gap-4 py-2.5">
      <span className="min-w-0 flex-1"><span className="block font-medium">{FIXTURES[id].label}</span><span className="block text-sm text-fg-3">{FIXTURES[id].about}</span></span>
      <span className="num shrink-0 text-right">
        {!step ? null : step.state === "waiting" ? <span className="text-fg-3">Waiting</span>
          : step.state === "running" ? <Status tone={id === "prefill" ? "read" : "ember"} live>Running <Seconds since={step.since} /></Status>
          : <span className="arrive flex items-center gap-2"><span>{fixed(step.row.tps, id === "prefill" ? 0 : 1)} <span className="text-fg-3">tok/s</span></span><Outcome ok /></span>}
      </span>
      {step?.state === "running" ? <div className="absolute inset-x-0 -bottom-px"><Progress value={null} label={`${FIXTURES[id].label} is running`} className={id === "prefill" ? "bg-read" : "bg-ember"} /></div> : null}
    </li>
  )
}

function Seconds({ since }: { since: number }) {
  const [now, setNow] = useState(() => performance.now())
  useEffect(() => { const t = setInterval(() => setNow(performance.now()), 200); return () => clearInterval(t) }, [])
  return <span className="num w-12 text-right text-fg-3">{(Math.max(0, now - since) / 1000).toFixed(1)} s</span>
}

function Results({ last, previous, onShare }: { last: Result | null; previous: Result | null; onShare(c: CardData): void }) {
  return (
    <Panel title="Last result" signal={last?.at ?? 0} light="var(--ok)" note={last ? `${last.model}, ${ago(last.at / 1000)}` : undefined} actions={last ? <Button size="sm" onClick={() => onShare(benchCard(last))}><IconShare />Share image</Button> : undefined}>
      {!last ? <Empty icon={<IconGauge />} title="No result yet">Run the benchmark. The result stays in this browser tab until you close it.</Empty> : (
        <>
          {last.shared ? <p className="mb-3 text-sm"><Status tone="warn" className="items-baseline whitespace-normal">Measured while other requests were running.</Status></p> : null}
          <dl className="grid grid-cols-2 gap-x-6 gap-y-5 md:max-xl:grid-cols-4">
            {ORDER.map((id) => {
              const row = last.rows[id], before = previous?.rows[id], digits = id === "prefill" ? 0 : 1
              // the three writing steps share a scale; reading is another measure and has its own
              const top = Math.max(...(id === "prefill" ? [id] : ORDER.filter((x) => x !== "prefill")).flatMap((x) => [last.rows[x].tps, previous?.rows[x]?.tps ?? 0]))
              const change = before?.tps ? ((row.tps - before.tps) / before.tps) * 100 : null
              return (
                <div key={id} className="min-w-0">
                  <dt className="text-sm text-fg-2"><i aria-hidden="true" className={cn("mr-2 inline-block size-2 rounded-xs", id === "prefill" ? "bg-read" : "bg-ember")} />{FIXTURES[id].label}</dt>
                  <dd className="num mt-1 text-3xl font-semibold tracking-tight"><Roll>{fixed(row.tps, digits)}</Roll><span className="ml-1.5 text-base font-normal tracking-normal text-fg-3">tok/s</span></dd>
                  <dd aria-hidden="true" className="relative mt-2 mb-1.5 h-1.5 rounded-full bg-raised">
                    <i key={last.at} className={cn("grow-in block h-full rounded-full", id === "prefill" ? "bg-read" : "bg-ember")} style={{ width: `${(row.tps / top) * 100}%` }} />
                    {before ? <i className="arrive absolute -top-1 h-3.5 w-0.5 bg-fg" style={{ left: `calc(${(before.tps / top) * 100}% - 1px)` }} title="The run before" /> : null}
                  </dd>
                  <dd className="num text-sm text-fg-3">{id === "prefill" ? `${int(row.n)} tokens read` : `${int(row.n)} tokens written`}{row.acc != null ? `, ${fixed(row.acc, 0)}% of guesses kept` : ""}</dd>
                  <dd className="num mt-1 text-sm text-fg-2">{before ? `Before: ${fixed(before.tps, digits)}${change === null ? "" : ` (${change >= 0 ? "+" : "−"}${Math.abs(change).toFixed(1)}%)`}` : "No earlier result"}</dd>
                </div>
              )
            })}
          </dl>
          {previous ? <p className="mt-4 text-sm text-fg-3">“Before”, the white mark, is the run of {ago(previous.at / 1000)}{previous.model === last.model ? "" : ` on ${previous.model}`}{previous.shared ? ", measured on a busy engine" : ""}.</p> : null}
          {ORDER.some((id) => last.rows[id].est) ? <p className="mt-2 text-sm text-fg-3">The server sent no timings for some steps: those rates come from the wall clock.</p> : null}
        </>
      )}
    </Panel>
  )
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
