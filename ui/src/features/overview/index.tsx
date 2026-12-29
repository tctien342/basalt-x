import type { ReactNode } from "react"
import { Link } from "react-router"
import { IconPlugConnectedX } from "@tabler/icons-react"
import { cn } from "cn"

import type { MetricsRequest, SlotRow } from "@/api/types"
import { slotAlias, slotRate, slotState, useEngine, type Frame } from "@/app/engine"
import { Page } from "@/app/page"
import { Roll, Rows } from "@/components/motion"
import { Badge, Status } from "@/components/ui/badge"
import { TimeChart } from "@/components/ui/chart"
import { Legend, Meter } from "@/components/ui/meter"
import { Empty, ErrorNote, Panel, Skeleton } from "@/components/ui/panel"
import { shortCpu, shortGpu } from "@/features/engine/info"
import { RecentErrors } from "@/features/engine/recent-errors"
import { copiesNote } from "@/lib/copies"
import { slowed } from "@/lib/heat"
import { aliasName, ago, bytes, duration, fixed, gib, int, isNum, NONE, percent, tokens } from "@/lib/format"
import { clientRequests, noneListed } from "@/lib/requests"
import { useMediaQuery } from "@/lib/useMediaQuery"
import { useNow } from "@/lib/useNow"
import { slotBg, slotColor, slotName } from "@/lib/slots"
import { useJob, useOverview } from "@/features/train/bits"
import { rests } from "@/scene/feed"
import { useShow } from "@/scene/show"
import { Explain } from "./explain"
import { FirstRequest, neverAsked } from "./first"
import { FloatLog } from "./float-log"
import { SlotExperts } from "./slot-experts"
import { ToolTiles } from "./tool-tiles"
import { cardName, last60, messageNow, readAll, readings, requestRead, room, trainingReadings, type Reading } from "./readings"
import { StageLine, StatusPanel } from "./stage-status"
import { RamHeat, Slow } from "./throttle"
import { LossPanel, NamesPanel } from "./training"

export default function OverviewPage() {
  const { frame, status, live } = useEngine(), wide = useMediaQuery("(min-width: 64rem)")
  const show = useShow(), night = useOverview().data?.window, asleep = rests(show), detail = useJob(asleep || show?.card ? show!.job.id : null).data
  if (!frame) {
    return (
      <Page title="Overview">
        {status === "offline"
          ? <Empty icon={<IconPlugConnectedX />} title="The engine is not answering">This page fills in by itself as soon as it is back.</Empty>
          : <div className="grid gap-4"><Skeleton className="h-28" /><Skeleton className="h-80" /></div>}
      </Page>
    )
  }
  const lost = live ? null : <ErrorNote>Connection lost. These are the last readings; trying again every 2 seconds.</ErrorNote>
  // While a model is trained the page is about that: a LoRA takes the place of the slots, which cannot run, and of their speed; a pack keeps them.
  const lora = asleep && !show!.job.pack, pack = !!show?.job.pack && (asleep || !!show.card)
  const now = show && (asleep || show.card) ? trainingReadings(show, frame, detail) : readings(frame), line = asleep ? null : <StageLine frame={frame} live={live} />
  const names = pack ? detail?.trainer?.names ?? show!.job.progress?.names : null
  const requests = neverAsked(frame) && frame.engine.model ? <FirstRequest model={frame.engine.model} className="min-h-0" /> : <Recent requests={frame.requests} base={frame.engine.model} narrow />
  // A phone scrolls. From 1024 px everything stands on one screen around the picture, and only panels scroll.
  if (!wide) {
    return (
      <Page title="Overview">
        <div className="grid gap-4">
          {lost}
          <Readings now={now} />
          <StatusPanel frame={frame} live={live} show={show} night={night} />
          <div data-stage className="relative h-88">{line}<Explain frame={frame} show={show} live={live} className="absolute right-0 bottom-0" /></div>
          {lora ? <LossPanel job={show!.job} detail={detail} height={200} /> : null}
          {pack ? <NamesPanel names={names} count={show!.job.progress?.names} className="max-h-96" /> : null}
          {lora ? null : <Slots frame={frame} rest={asleep ? messageNow(night, pack) : undefined} />}
          <RecentErrors />
          <Devices frame={frame} />
          <Experts frame={frame} />
          {asleep ? null : <Speed frame={frame} />}
          {requests}
          <Memory frame={frame} />
        </div>
      </Page>
    )
  }
  return (
    <div className="h-full min-h-160">
      <h1 className="sr-only">Overview</h1>
      <div className="grid h-full grid-cols-[17rem_minmax(0,1fr)_18.5rem] grid-rows-[auto_minmax(0,1fr)_14rem] gap-4 p-4 xl:grid-cols-[18rem_minmax(0,1fr)_20rem]">
        <div className="col-span-2 grid gap-3">{lost}<Readings now={now} open /></div>
        <div className="row-span-3 flex min-h-0 flex-col gap-4 overflow-y-auto pb-16 [@media(max-height:55rem)]:gap-2.5">
          <StatusPanel frame={frame} live={live} show={show} night={night} className="shrink-0" />
          <RecentErrors className="shrink-0" />
          <Devices frame={frame} />
          <Experts frame={frame} />
          <Memory frame={frame} />
        </div>
        {lora ? null : <div className="flex min-h-0 flex-col justify-center"><Slots frame={frame} narrow rest={asleep ? messageNow(night, pack) : undefined} /></div>}
        <div data-stage className={cn("relative cursor-grab active:cursor-grabbing", lora && "col-span-2")}>
          {line}
          <FloatLog className="absolute top-2 right-0 max-h-48 w-3/4 max-w-120" />
          <Explain frame={frame} show={show} live={live} className="absolute right-0 bottom-0" />
        </div>
        {lora ? <LossPanel job={show!.job} detail={detail} height={124} className="col-span-2" /> : (
          <div className="col-span-2 grid min-h-0 grid-cols-[minmax(0,1fr)_minmax(0,1.2fr)] gap-4">
            {asleep ? <NamesPanel names={names} count={show!.job.progress?.names} /> : <Speed frame={frame} narrow />}
            {pack && !asleep ? <NamesPanel names={names} count={show!.job.progress?.names} /> : requests}
          </div>
        )}
      </div>
    </div>
  )
}

/** `open` readings stand on the picture without a frame. */
function Readings({ now, open }: { now: Reading[]; open?: boolean }) {
  return (
    <section aria-label="Now" className={open ? "grid grid-cols-4 gap-4 px-1" : "grid grid-cols-2 gap-px overflow-hidden rounded-lg border border-line bg-line sm:grid-cols-4"}>
      {now.map((r) => (
        <div key={r.label} className={cn("min-w-0 transition-colors duration-500", open ? "border-l border-line-strong pl-3" : "bg-surface px-4 py-3.5")}>
          <p className="text-sm text-fg-2">{r.label}</p>
          <p className={cn("font-semibold tracking-tight transition-colors duration-500", open ? "text-3xl xl:text-4xl" : "mt-1 text-3xl", r.dim ? "text-fg-2" : r.tone)}><Roll>{r.value}</Roll>{r.unit ? <span className="ml-1.5 text-base font-normal tracking-normal text-fg-3">{r.unit}</span> : null}</p>
          <p className="mt-0.5 text-sm text-pretty text-fg-3">{r.note}</p>
        </div>
      ))}
    </section>
  )
}

function Speed({ frame, narrow }: { frame: Frame; narrow?: boolean }) {
  const h = frame.history, { reads } = useEngine(), height = narrow ? 104 : 132
  const lines = (all: (number | null)[] | undefined, each: (number | null)[][]) => [
    { label: "All", color: "var(--fg-3)", values: last60(all), faint: true },
    ...each.map((v, i) => ({ label: slotName(i, frame.slots?.[i]?.system), color: slotColor(i, frame.slots?.[i]?.system), values: v.some(Boolean) ? last60(v) : [] })),   // a slot that did nothing has no line
  ]
  const chart = (title: string, label: string, series: ReturnType<typeof lines>) => (
    <div className="min-w-0"><p className="mb-2 text-sm text-fg-2">{title}</p><TimeChart height={height} area={false} label={label} format={(v) => `${int(v)} tok/s`} series={series} /></div>
  )
  return (
    <Panel title="Speed" note={narrow ? undefined : "Tokens per second, last minute"} className="min-h-0" bodyClassName="overflow-hidden"
      actions={<Legend items={[{ label: "All", className: "bg-fg-3" }, ...(frame.slots ?? []).map((_, i) => ({ label: narrow && !frame.slots?.[i]?.system ? String(i + 1) : slotName(i, frame.slots?.[i]?.system), className: slotBg(i, frame.slots?.[i]?.system) }))]} />}>
      <div className={cn("grid gap-5", narrow ? "grid-cols-2" : "sm:grid-cols-2")}>
        {chart(narrow ? "Generating, tok/s" : "Generating", "Generating speed of each slot over the last minute", lines(h?.tok_s, h?.slot_tok_s ?? []))}
        {chart("Reading prompts", "Prompt reading speed of each slot over the last minute", lines(readAll(h?.prefill_tok_s_mean, reads), reads))}
      </div>
    </Panel>
  )
}

/** `rest`: the engine sleeps for a training, and this is what a message does. */
function Slots({ frame, narrow, rest }: { frame: Frame; narrow?: boolean; rest?: string }) {
  const active = frame.live.slots?.active ?? 0, slots = frame.slots?.length ? frame.slots : rest ? Array.from({ length: frame.live.slots?.total ?? 0 }, () => ({}) as SlotRow) : []
  const chats = slots.filter((s) => !s.system).length
  return (
    <Panel title="Slots" note={narrow ? undefined : chats === 1 ? "One conversation at a time" : `${chats} conversations can run at once`} signal={active} light="var(--ember)" className="min-h-0" bodyClassName="overflow-y-auto px-0 pb-1">
      {rest ? <p className="mx-4 mb-2 text-sm text-pretty text-fg-2">{rest}</p> : null}
      <ul className={cn("divide-y divide-line transition-opacity duration-500", rest && "opacity-50")}>
        {slots.map((s, i) => {
          const st = slotState(s), run = s.is_processing ? s : s.last, used = s.ctx_used ?? 0, limit = s.n_ctx ?? 0
          return (
            <li key={s.id ?? i} className="relative isolate px-4 py-2.5">
              <ToolTiles on={!!s.tool && s.state === "decoding" && !s.held} color={slotColor(i, s.system)} />
              {/* the light of a slot at work: it stays as long as the slot does */}
              <i aria-hidden="true" className={cn("pointer-events-none absolute inset-0 opacity-0 transition-opacity duration-700", s.is_processing && !s.held && !s.background && "opacity-100")} style={{ background: `linear-gradient(90deg, color-mix(in oklab, ${slotColor(i, frame.slots?.[i]?.system)} 13%, transparent), transparent 70%)` }} />
              <p className="flex items-center justify-between gap-3"><span className="flex items-center gap-2 font-medium"><i aria-hidden="true" className={cn("h-3.5 w-1 rounded-full transition-[opacity,transform] duration-500", slotBg(i, frame.slots?.[i]?.system), (!s.is_processing || s.background) && "scale-y-60 opacity-40")} /><span className="whitespace-nowrap" title={s.system ? "Kept for the engine's own yes or no questions, so they never wait behind a chat" : undefined}>{slotName(i, s.system)}</span><Status tone={st.tone} live={st.busy} className="text-sm font-normal whitespace-nowrap text-fg-2">{s.background && !s.held ? <span title="The server's own work. It pauses when you ask something, and gives its slot up when all are taken.">Background</span> : st.word}</Status></span><span className="num whitespace-nowrap">{rest ? <span className="text-sm text-fg-3">{used ? "Keeps its context" : "Free"}</span> : slotRate(s)}</span></p>
              {rest ? null : (
                <>
                  <p className="flex items-baseline justify-between gap-3 text-sm text-fg-2"><span className="min-w-0 truncate">{run ? <span className={cn("transition-colors duration-500", run !== s && "text-fg-3")} title={run === s ? undefined : "The last request in this slot"}>{run.background ? <span title={`${run.background}, ${slotAlias(run, frame)}`}>{run.background}</span> : slotAlias(run, frame)}{isNum(run.generated) && run.generated > 0 ? <span className="num text-fg-3">, {int(run.generated)} tokens</span> : null}</span> : <span className="text-fg-3">{s.system ? "For checks and decisions" : used ? "Keeps its last conversation" : "Free"}</span>}</span><span className="num shrink-0 text-xs text-fg-3">{used && (!s.system || run) ? `${tokens(used)} of ${tokens(limit)}` : ""}</span></p>
                  <Meter className={cn("mt-2 mb-0.5 h-1", s.system && !run && "invisible")} live={s.state === "prefill" && !s.held} total={limit} label={`${int(used)} of ${int(limit)} context tokens used`} parts={[{ label: "Used", value: used, className: s.is_processing && !s.background ? slotBg(i, frame.slots?.[i]?.system) : "bg-fg-3" }]} />
                  <SlotExperts slot={s} color={slotColor(i, s.system)} />
                </>
              )}
            </li>
          )
        })}
      </ul>
    </Panel>
  )
}

const FINISH: Record<string, { word: string; tone: "neutral" | "warn" | "err" }> = {
  length: { word: "Hit limit", tone: "warn" }, cancelled: { word: "Cancelled", tone: "neutral" }, cancel: { word: "Cancelled", tone: "neutral" }, error: { word: "Failed", tone: "err" },
}

function Recent({ requests: all, base, narrow }: { requests: MetricsRequest[]; base?: string | null; narrow?: boolean }) {
  const requests = clientRequests(all), now = useNow(1)
  const pad = narrow ? "py-1.5 pr-3 last:pr-4" : "py-2 pr-4", th = `${pad} font-normal whitespace-nowrap`, td = `num ${pad} whitespace-nowrap`
  return (
    <Panel title="Last requests" actions={<Link to="/requests" className="rounded-sm text-sm text-fg-2 underline-offset-3 hover:text-fg hover:underline">All requests</Link>} signal={requests[0]?.id} className="min-h-0" bodyClassName="@container overflow-auto px-0 pt-0 pb-1">
      {requests.length === 0 ? <Empty title={noneListed(all)}>A request appears here when a client calls the engine.</Empty> : (
        <table className="w-full text-left text-sm">
          <thead className="sticky top-0 bg-surface text-fg-3"><tr className="border-b border-line"><th className={cn(th, "pl-4")}>Model</th><th className={cn(th, "text-right")}>Prompt</th><th className={cn(th, "text-right", narrow && "@max-[27rem]:hidden")}>{narrow ? "Cached" : "From cache"}</th>{narrow ? null : <th className={cn(th, "text-right")}>First token</th>}<th className={cn(th, "text-right")}>Written</th><th className={cn(th, "text-right")}>{narrow ? "tok/s" : "Speed"}</th><th className={cn(th, "text-right")}>Ended</th></tr></thead>
          <Rows as="tbody" className="divide-y divide-line">
            {requests.slice(0, narrow ? 12 : 8).map((r, i) => {
              const f = r.finish ? FINISH[r.finish] : undefined, read = requestRead(r)
              return (
                <tr key={r.id ?? i} className={i > 7 ? "max-lg:hidden" : undefined}>
                  <td className={cn("py-1.5 pr-3 pl-4", narrow ? "max-w-32" : "max-w-48")}><span className="flex items-center gap-2"><span className="truncate text-base" title={r.model ?? undefined}>{aliasName(r.model, base)}</span>{f ? <Badge tone={f.tone}>{f.word}</Badge> : null}</span></td>
                  <td className={cn(td, "text-right")} title={read === null ? undefined : `${int(read)} tokens read`}>{tokens(r.prompt_tokens)}</td>
                  <td className={cn(td, "text-right text-fg-2", narrow && "@max-[27rem]:hidden")}>{percent(r.reused, r.prompt_tokens)}</td>
                  {narrow ? null : <td className={cn(td, "text-right text-fg-2")}>{duration(r.ttft_s)}</td>}
                  <td className={cn(td, "text-right")}>{int(r.output_tokens)}</td>
                  <td className={cn(td, "text-right")}>{isNum(r.decode_tok_s) ? `${fixed(r.decode_tok_s, 0)}${narrow ? "" : " tok/s"}` : NONE}</td>
                  <td className={cn(td, "text-right text-fg-3")}>{narrow ? ago(r.time, now).replace(" ago", "") : ago(r.time, now)}</td>
                </tr>
              )
            })}
          </Rows>
        </table>
      )}
    </Panel>
  )
}

const GPU_COLOR = ["var(--gpu0)", "var(--gpu1)"], GPU_BG = ["bg-gpu0", "bg-gpu1"]

/** What computes the model: the cards, and the processor for the experts that stay in RAM. */
function Devices({ frame }: { frame: Frame }) {
  const { cpu } = useEngine(), hw = frame.hardware, fixed = frame.hardware_static, gpus = hw?.gpus ?? []
  const ram = hw?.ram_used ?? 0, experts = (hw?.ram_parts as { experts?: number } | null | undefined)?.experts ?? 0
  const heat = hw?.thermals, slow = slowed(hw)
  return (
    <Panel title="Processing devices" className="shrink-0">
      <TimeChart height={56} top={100} area={false} label="Load of each card and the processor over the last minute" format={(v) => `${int(v)}%`}
        series={[
          ...gpus.map((g, i) => ({ label: `Card ${g.index ?? i}`, color: GPU_COLOR[i % 2], values: last60(frame.history?.gpus?.[i]?.util) })),
          { label: "CPU", color: "var(--ram)", values: last60(cpu) },
        ]} />
      <div className="mt-4 grid gap-4">
        {gpus.map((g, i) => {
          const p = g.vram_parts ?? {}, used = g.mem_used ?? 0, known = (p.experts ?? 0) + (p.kv ?? 0)
          return (
            <Device key={g.index ?? i} name={`Card ${g.index ?? i}`} model={shortGpu(fixed?.gpus?.[i]?.name)} color={GPU_BG[i % 2]} load={g.util} state={<Slow all={slow} place={i ? "gpu1" : "gpu0"} />} used={used} total={g.mem_total ?? 0} memory="memory"
              parts={[
                { label: "Experts", value: known ? p.experts ?? 0 : used, className: GPU_BG[i % 2] },
                { label: "Conversations", value: p.kv ?? 0, className: "bg-ember" },
                { label: "Other", value: known ? used - known : 0, className: "bg-fg-3" },
              ]}>
              <span>{int(g.power)} of {int(g.power_limit)} W</span><span className={cn((g.temp ?? 0) >= 85 && "text-warn")}>{int(g.temp)} °C</span>
            </Device>
          )
        })}
        <Device name="CPU" model={shortCpu(fixed?.cpu_name).replace(/^(Intel|AMD) /, "")} color="bg-ram" load={hw?.cpu} state={<Slow all={slow} place="cpu" />} used={ram} total={hw?.ram_total ?? 0} memory="RAM"
          parts={[{ label: "Experts", value: experts, className: "bg-ram" }, { label: "Other", value: Math.max(0, ram - experts), className: "bg-fg-3" }]}>
          {isNum(fixed?.threads) ? <span>{int(fixed.threads)} threads</span> : null}
          {heat?.cpu.some((c) => c.temp !== null) ? <span>{heat.cpu.flatMap((c) => (c.temp === null ? [] : [int(c.temp)])).join(", ")} °C</span> : null}
        </Device>
        {heat ? <RamHeat thermals={heat} all={slow} /> : null}
        {heat?.ssd.length ? <p className="num flex items-baseline justify-between gap-2 text-sm"><span className="text-fg-2">SSD</span><span className="flex items-center gap-2 text-fg-3"><Slow all={slow} place="ssd" />{heat.ssd.map((s) => int(s.temp)).join(", ")} °C</span></p> : null}
      </div>
    </Panel>
  )
}

function Device({ name, model, color, load, state, used, total, memory, parts, children }: {
  name: string; model: string; color: string; load?: number | null; state?: ReactNode; used: number; total: number; memory: string; parts: { label: string; value: number; className: string }[]; children: ReactNode
}) {
  return (
    <div>
      <p className="flex items-baseline gap-2"><i aria-hidden="true" className={cn("size-2 shrink-0 self-center rounded-xs", color)} /><span className="shrink-0 font-medium">{name}</span><span className="min-w-0 truncate text-sm text-fg-3" title={model}>{model}</span><span className="num ml-auto flex shrink-0 items-center gap-2">{state}{int(load)}% load</span></p>
      <Meter className="my-2" total={total} label={`${gib(used)} of ${gib(total)} GiB ${memory} used`} parts={parts} />
      <p className="num flex flex-wrap justify-between gap-x-3 text-sm text-fg-3"><span><span className="text-fg-2">{gib(used, total > 100 * 1024 ** 3 ? 0 : 1)}</span> of {gib(total, total > 100 * 1024 ** 3 ? 0 : 1)} GiB{memory === "RAM" ? " RAM" : ""}</span>{children}</p>
    </div>
  )
}

function Experts({ frame }: { frame: Frame }) {
  const r = room(frame), map = frame.experts_map, copies = frame.expert_copies
  const part = (frame.slots ?? []).some((x) => x.is_processing && x.experts && x.experts.kept < x.experts.of)
  if (!r) return null
  const all = r.card0 + r.card1, short = r.total - all
  const parts = [{ label: cardName(frame, 0), value: r.card0, className: "bg-gpu0" }, { label: cardName(frame, 1), value: r.card1, className: "bg-gpu1" }].filter((x) => x.value > 0)
  return (
    <Panel title="Experts" note={short > 0 ? `${percent(all, r.total)} fit on the cards` : "All fit on the cards"} className="shrink-0">
      <Meter className="h-2" total={Math.max(all, r.total)} label={`Room for ${int(r.card0)} experts on ${cardName(frame, 0)} and ${int(r.card1)} on ${cardName(frame, 1)}, of ${int(r.total)}`} parts={parts} />
      <div className="mt-2.5"><Legend items={[...parts.map((x) => ({ ...x, value: int(x.value) })), ...(map?.tier?.includes(2) ? [{ label: "Used from RAM", className: "bg-ram" }] : [])]} /></div>
      {copies && copies.room > 0 ? <p className="num mt-1.5 flex flex-wrap items-baseline justify-between gap-x-3 text-sm"><span className="text-fg-2" title="Of the experts that no card held and that a 2-bit copy in RAM was allowed to serve, the part that it did serve">From 2-bit copies</span><span>{copiesNote(copies, frame.copies_lately)}</span></p> : null}
      {map?.tier?.length ? <p className="lg:[@media(max-height:64rem)]:hidden mt-2 text-sm text-pretty text-fg-3">A block of the picture is {Math.round(r.total / map.tier.length)} experts, brighter when used more.{part ? " Dark ones stand for the experts that no running slot may pick: how many, not which." : ""} The rest of it is explained under What you see.</p> : null}
    </Panel>
  )
}

function Memory({ frame }: { frame: Frame }) {
  const c = frame.conversation ?? {}, pool = frame.kv_pool, e = frame.engine
  const t = frame.table_rows, x = frame.expert_copies, disk = isNum(c.disk_budget) && c.disk_budget > 0
  const rows = [
    ...(pool ? [{ label: "Active conversations", used: pool.used_cells, total: pool.total_cells, text: `${tokens(pool.used_cells)} of ${tokens(pool.total_cells)} tokens`, note: "", cls: "bg-ember" }] : []),
    { label: "Saved in RAM", used: c.bytes, total: isNum(e.conversation_cache_mib) ? e.conversation_cache_mib * 1024 ** 2 : null, text: `${bytes(c.bytes)}${isNum(e.conversation_cache_mib) ? ` of ${bytes(e.conversation_cache_mib * 1024 ** 2)}` : ""}`, note: `${int(c.parked)} chats`, cls: "bg-read" },
    ...(disk ? [{ label: "Saved on disk", used: c.disk_bytes as number, total: c.disk_budget as number, text: `${bytes(c.disk_bytes)} of ${bytes(c.disk_budget)}`, note: `${int(c.disk_files)} files`, cls: "bg-read" }] : []),
    ...(t && t.room > 0 ? [{ label: "PLE rows in RAM", used: t.held, total: t.room, text: `${bytes(t.bytes)} of ${bytes((t.bytes / Math.max(1, t.held)) * t.room)}`, note: isNum(t.ssd_share) ? `${percent(t.ssd_share, 1)} read from the SSD` : "", cls: "bg-ram" }] : []),
    ...(x && (x.room > 0 || x.target > 0) ? [{ label: "2-bit copies", used: x.held, total: x.room, text: `${bytes(x.held * x.bytes)} of ${bytes(x.room * x.bytes)}`, note: x.room === x.target ? `${int(x.held)} of ${int(x.experts)} experts` : `${x.target > x.room ? "growing" : "shrinking"} to ${bytes(x.target * x.bytes)}`, cls: "bg-ram" }] : []),
  ]
  return (
    <Panel title="Memory" signal={c.parked} light="var(--read)" className="shrink-0">
      <ul className="grid gap-3">
        {rows.map((r) => (
          <li key={r.label}>
            <p className="flex flex-wrap items-baseline justify-between gap-x-3"><span><span className="font-medium">{r.label}</span> <span className="num text-sm text-fg-3">{r.note}</span></span><span className="num text-sm text-fg-2">{r.text}</span></p>
            <Meter className="mt-2" total={r.total ?? 0} label={`${r.label}: ${r.text}`} parts={[{ label: r.label, value: r.used ?? 0, className: r.cls }]} />
          </li>
        ))}
      </ul>
    </Panel>
  )
}
