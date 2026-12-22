import { memo } from "react"
import { Link } from "react-router"
import { IconPlugConnectedX } from "@tabler/icons-react"
import { cn } from "cn"

import type { GpuReading, MetricsRequest } from "@/api/types"
import { slotAlias, slotRate, slotState, useEngine, type Frame } from "@/app/engine"
import { Page } from "@/app/page"
import { Badge, Status } from "@/components/ui/badge"
import { TimeChart } from "@/components/ui/chart"
import { Legend, Meter } from "@/components/ui/meter"
import { Empty, ErrorNote, Panel, Skeleton } from "@/components/ui/panel"
import { RecentErrors } from "@/features/engine/recent-errors"
import { aliasName, ago, bytes, duration, fixed, gib, int, isNum, NONE, percent, tokens } from "@/lib/format"
import { heat, last60, placement, readings, requestRead } from "./readings"

export default function OverviewPage() {
  const { frame, status, live } = useEngine()
  if (!frame) {
    return (
      <Page title="Overview">
        {status === "offline"
          ? <Empty icon={<IconPlugConnectedX />} title="The engine is not answering">This page fills in by itself as soon as it is back.</Empty>
          : <div className="grid gap-4"><Skeleton className="h-28" /><Skeleton className="h-80" /></div>}
      </Page>
    )
  }
  return (
    <Page title="Overview">
      {live ? null : <div className="mb-4"><ErrorNote>Connection lost. These are the last readings; trying again every 2 seconds.</ErrorNote></div>}
      <div className={cn("grid gap-4 xl:grid-cols-[minmax(0,1fr)_minmax(20rem,26rem)]", !live && "opacity-60")}>
        <div className="flex min-w-0 flex-col gap-4">
          <Readings frame={frame} />
          <RecentErrors />
          <Speed frame={frame} />
          <Slots frame={frame} />
          <Recent requests={frame.requests} base={frame.engine.model} />
        </div>
        <div className="grid min-w-0 content-start gap-4 md:max-xl:grid-cols-2">
          <Gpus frame={frame} />
          <Experts frame={frame} />
          <Memory frame={frame} />
        </div>
      </div>
    </Page>
  )
}

function Readings({ frame }: { frame: Frame }) {
  return (
    <section aria-label="Now" className="grid grid-cols-2 gap-px overflow-hidden rounded-lg border border-line bg-line lg:grid-cols-4">
      {readings(frame).map((r) => (
        <div key={r.label} className="min-w-0 bg-surface px-4 py-3.5">
          <p className="text-sm text-fg-2">{r.label}</p>
          <p className={cn("num mt-1 text-3xl font-semibold tracking-tight", r.dim && "text-fg-2")}>{r.value}{r.unit ? <span className="ml-1.5 text-base font-normal tracking-normal text-fg-3">{r.unit}</span> : null}</p>
          <p className="mt-0.5 text-sm text-pretty text-fg-3">{r.note}</p>
        </div>
      ))}
    </section>
  )
}

function Speed({ frame }: { frame: Frame }) {
  const h = frame.history
  return (
    <Panel title="Speed" note="Tokens per second, last minute">
      <div className="grid gap-x-8 gap-y-5 lg:grid-cols-2">
        <div><p className="mb-2 text-sm text-fg-2"><i aria-hidden="true" className="mr-2 inline-block size-2 rounded-xs bg-ember" />Generating, all slots</p>
          <TimeChart label="Generating speed over the last minute" format={(v) => `${int(v)} tok/s`} series={[{ label: "Generating", color: "var(--ember)", values: last60(h?.tok_s) }]} /></div>
        <div><p className="mb-2 text-sm text-fg-2"><i aria-hidden="true" className="mr-2 inline-block size-2 rounded-xs bg-read" />Reading prompts</p>
          <TimeChart label="Prompt reading speed over the last minute" format={(v) => `${int(v)} tok/s`} series={[{ label: "Reading", color: "var(--read)", values: last60(h?.prefill_tok_s_mean) }]} /></div>
      </div>
    </Panel>
  )
}

function Slots({ frame }: { frame: Frame }) {
  const slots = frame.slots ?? []
  return (
    <Panel title="Slots" note={`${slots.length} conversations can run at once`} bodyClassName="px-0 pb-1">
      <ul className="divide-y divide-line">
        {slots.map((s, i) => {
          const st = slotState(s), used = s.ctx_used ?? 0, limit = s.n_ctx ?? 0, reading = s.state === "prefill"
          return (
            <li key={s.id ?? i} className="grid min-h-15 grid-cols-[1fr_auto] items-center gap-x-5 gap-y-1.5 px-4 py-2 sm:grid-cols-[6.75rem_minmax(0,1fr)_minmax(8rem,14rem)_5.5rem]">
              <Status tone={st.tone} live={st.busy} className="font-medium">{st.word}</Status>
              <span className="min-w-0 max-sm:order-3 max-sm:col-span-2">
                {s.is_processing ? (
                  <><span className="block truncate">{slotAlias(s, frame)}</span><span className="num block truncate text-sm text-fg-3">{[isNum(s.generated) && s.generated > 0 ? `${int(s.generated)} tokens written` : "", s.reasoning_effort ? `${s.reasoning_effort} effort` : ""].filter(Boolean).join(", ")}</span></>
                ) : <span className="text-fg-3">{used ? "Keeps its last conversation" : "Free"}</span>}
              </span>
              <span className="max-sm:order-4 max-sm:col-span-2">
                <Meter total={limit} label={`${int(used)} of ${int(limit)} context tokens used`} parts={[{ label: "Used", value: used, className: s.is_processing ? "bg-ember" : "bg-fg-3" }]} />
                <span className="num mt-1.5 block text-sm text-fg-3">{used ? <><span className="text-fg-2">{tokens(used)}</span> of {tokens(limit)} context</> : "Empty"}</span>
              </span>
              <span className={cn("num text-right", reading ? "text-read" : "text-fg")}>{slotRate(s)}</span>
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

function Recent({ requests, base }: { requests: MetricsRequest[]; base?: string | null }) {
  const th = "py-2 pr-4 font-normal whitespace-nowrap", td = "num py-2 pr-4 whitespace-nowrap"
  return (
    <Panel title="Last requests" actions={<Link to="/requests" className="rounded-sm text-sm text-fg-2 underline-offset-3 hover:text-fg hover:underline">All requests</Link>} bodyClassName="overflow-x-auto px-0 pb-1">
      {requests.length === 0 ? <Empty title="No requests yet">They appear here when a client calls the engine.</Empty> : (
        <table className="w-full text-left text-sm">
          <thead className="text-fg-3"><tr className="border-b border-line"><th className={cn(th, "pl-4")}>Model</th><th className={cn(th, "text-right")}>Prompt</th><th className={cn(th, "text-right")}>From cache</th><th className={cn(th, "text-right")}>First token</th><th className={cn(th, "text-right")}>Written</th><th className={cn(th, "text-right")}>Speed</th><th className={cn(th, "text-right")}>Ended</th></tr></thead>
          <tbody className="divide-y divide-line">
            {requests.slice(0, 8).map((r, i) => {
              const f = r.finish ? FINISH[r.finish] : undefined, read = requestRead(r)
              return (
                <tr key={r.id ?? i}>
                  <td className="max-w-64 py-2 pr-4 pl-4"><span className="flex items-center gap-2"><span className="truncate text-base">{aliasName(r.model, base)}</span>{f ? <Badge tone={f.tone}>{f.word}</Badge> : null}</span></td>
                  <td className={cn(td, "text-right")} title={read === null ? undefined : `${int(read)} tokens read`}>{tokens(r.prompt_tokens)}</td>
                  <td className={cn(td, "text-right text-fg-2")}>{percent(r.reused, r.prompt_tokens)}</td>
                  <td className={cn(td, "text-right text-fg-2")}>{duration(r.ttft_s)}</td>
                  <td className={cn(td, "text-right")}>{int(r.output_tokens)}</td>
                  <td className={cn(td, "text-right")}>{isNum(r.decode_tok_s) ? `${fixed(r.decode_tok_s, 0)} tok/s` : NONE}</td>
                  <td className={cn(td, "text-right text-fg-3")}>{ago(r.time)}</td>
                </tr>
              )
            })}
          </tbody>
        </table>
      )}
    </Panel>
  )
}

const GPU_COLOR = ["var(--gpu0)", "var(--gpu1)"], GPU_BG = ["bg-gpu0", "bg-gpu1"]

function Gpus({ frame }: { frame: Frame }) {
  const gpus = frame.hardware?.gpus ?? [], names = frame.hardware_static?.gpus ?? []
  return (
    <Panel title="Graphics cards" note={shortName(names[0]?.name)}>
      <TimeChart height={72} top={100} area={false} label="Load of each card over the last minute" format={(v) => `${int(v)}%`}
        series={gpus.map((g, i) => ({ label: `Card ${g.index ?? i}`, color: GPU_COLOR[i % 2], values: last60(frame.history?.gpus?.[i]?.util) }))} />
      <div className="mt-4 grid gap-4">{gpus.map((g, i) => <Gpu key={g.index ?? i} g={g} i={i} />)}</div>
    </Panel>
  )
}
const shortName = (s?: string) => (s ?? "").replace(/^NVIDIA\s+(GeForce\s+)?/, "")

function Gpu({ g, i }: { g: GpuReading; i: number }) {
  const p = g.vram_parts ?? {}, total = g.mem_total ?? 0, used = g.mem_used ?? 0, known = (p.experts ?? 0) + (p.kv ?? 0)
  return (
    <div>
      <p className="flex items-baseline gap-2"><i aria-hidden="true" className={cn("size-2 self-center rounded-xs", GPU_BG[i % 2])} /><span className="font-medium">Card {g.index ?? i}</span><span className="num ml-auto">{int(g.util)}% load</span></p>
      <Meter className="my-2" total={total} label={`${gib(used)} of ${gib(total)} GiB memory used`} parts={[
        { label: "Experts", value: known ? p.experts ?? 0 : used, className: GPU_BG[i % 2] },
        { label: "Conversations", value: p.kv ?? 0, className: "bg-ember" },
        { label: "Other", value: known ? used - known : 0, className: "bg-fg-3" },
      ]} />
      <p className="num flex flex-wrap justify-between gap-x-3 text-sm text-fg-3"><span><span className="text-fg-2">{gib(used)}</span> of {gib(total)} GiB</span><span>{int(g.power)} W of {int(g.power_limit)} W</span><span className={cn((g.temp ?? 0) >= 85 && "text-warn")}>{int(g.temp)} °C</span></p>
    </div>
  )
}

function Experts({ frame }: { frame: Frame }) {
  const p = placement(frame), map = frame.experts_map
  if (!p || !map?.tier) return null
  const off = p.ram + p.disk, share = (n: number) => percent(n, p.total)
  return (
    <Panel title="Experts" note={off ? `${share(off)} outside the cards` : "All on the cards"}>
      <Meter className="h-2" total={p.total} label={`Card 0 ${share(p.local)}, card 1 ${share(p.peer)}, RAM ${share(p.ram)}, disk ${share(p.disk)}`} parts={[
        { label: "Card 0", value: p.local, className: "bg-gpu0" }, { label: "Card 1", value: p.peer, className: "bg-gpu1" },
        { label: "RAM", value: p.ram, className: "bg-ram" }, { label: "Disk", value: p.disk, className: "bg-err" }]} />
      <div className="mt-2.5"><Legend items={[
        { label: "Card 0", value: share(p.local), className: "bg-gpu0" }, { label: "Card 1", value: share(p.peer), className: "bg-gpu1" }, { label: "RAM", value: share(p.ram), className: "bg-ram" },
        ...(p.disk ? [{ label: "Disk", value: share(p.disk), className: "bg-err" }] : [])]} /></div>
      <ExpertMap tier={map.tier} recent={map.recent} />
      <p className="mt-2 text-sm text-pretty text-fg-3">{int(p.total)} of {int(map.total)} experts, first layer at the left. Brighter was used more in the last seconds.</p>
    </Panel>
  )
}

const TIER = ["var(--gpu0)", "var(--gpu1)", "var(--ram)", "var(--err)"], ROWS = 12

const ExpertMap = memo(function ExpertMap({ tier, recent }: { tier: number[]; recent?: number[] }) {
  const cols = Math.ceil(tier.length / ROWS), h = heat(recent, tier.length)
  return (
    <svg aria-hidden="true" viewBox={`0 0 ${cols * 8} ${ROWS * 8}`} className="mt-4 w-full">
      {tier.map((t, i) => <rect key={i} x={Math.floor(i / ROWS) * 8 + 0.75} y={(i % ROWS) * 8 + 0.75} width="6.5" height="6.5" rx="1.5" fill={TIER[t] ?? "var(--raised)"} opacity={0.16 + 0.84 * h[i]} style={{ transition: "opacity 600ms" }} />)}
    </svg>
  )
})

function Memory({ frame }: { frame: Frame }) {
  const c = frame.conversation ?? {}, pool = frame.kv_pool, hw = frame.hardware, e = frame.engine
  const disk = isNum(c.disk_budget) && c.disk_budget > 0
  const rows = [
    ...(pool ? [{ label: "Active conversations", used: pool.used_cells, total: pool.total_cells, text: `${tokens(pool.used_cells)} of ${tokens(pool.total_cells)} tokens`, note: "shared by all slots", cls: "bg-ember" }] : []),
    { label: "Saved in RAM", used: c.bytes, total: isNum(e.conversation_cache_mib) ? e.conversation_cache_mib * 1024 ** 2 : null, text: `${bytes(c.bytes)}${isNum(e.conversation_cache_mib) ? ` of ${bytes(e.conversation_cache_mib * 1024 ** 2)}` : ""}`, note: `${int(c.parked)} conversations`, cls: "bg-read" },
    ...(disk ? [{ label: "Saved on disk", used: c.disk_bytes as number, total: c.disk_budget as number, text: `${bytes(c.disk_bytes)} of ${bytes(c.disk_budget)}`, note: `${int(c.disk_files)} files`, cls: "bg-read" }] : []),
    { label: "System RAM", used: hw?.ram_used, total: hw?.ram_total, text: `${gib(hw?.ram_used, 0)} of ${gib(hw?.ram_total, 0)} GiB`, note: `processor at ${int(hw?.cpu)}%`, cls: "bg-fg-3" },
  ]
  return (
    <Panel title="Memory">
      <ul className="grid gap-4">
        {rows.map((r) => (
          <li key={r.label}>
            <p className="flex flex-wrap items-baseline justify-between gap-x-3"><span className="font-medium">{r.label}</span><span className="num text-sm text-fg-2">{r.text}</span></p>
            <Meter className="my-2" total={r.total ?? 0} label={`${r.label}: ${r.text}`} parts={[{ label: r.label, value: r.used ?? 0, className: r.cls }]} />
            <p className="text-sm text-fg-3">{r.note}</p>
          </li>
        ))}
      </ul>
    </Panel>
  )
}
