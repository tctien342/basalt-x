/** The scheduler and the memory, as they are this second. */
import { useState, type ReactNode } from "react"
import { cn } from "cn"

import { api } from "@/api/client"
import { slotState, type Frame } from "@/app/engine"
import { Button } from "@/components/ui/button"
import { Legend, Meter, type MeterPart } from "@/components/ui/meter"
import { Confirm } from "@/components/ui/overlay"
import { Panel } from "@/components/ui/panel"
import { toast } from "@/components/ui/toast"
import { aliasName, bytes, duration, gib, int, isNum, tokens } from "@/lib/format"
import { MIB, type EngineInfo } from "./info"

const API: Record<string, string> = { openai: "OpenAI", anthropic: "Anthropic" }

function Line({ label, value, note }: { label: string; value: ReactNode; note?: ReactNode }) {
  return (
    <div className="flex flex-wrap items-baseline justify-between gap-x-4 py-1.5">
      <dt>{label}</dt><dd className="num ml-auto font-medium">{value}</dd>
      {note ? <dd className="w-full text-sm text-fg-3">{note}</dd> : null}
    </div>
  )
}

export function Scheduler({ frame }: { frame: Frame }) {
  const l = frame.live, e = frame.engine as EngineInfo, pool = frame.kv_pool, queue = l.queue ?? [], slots = frame.slots ?? []
  const waited = queue.map((q) => q.waited_s).filter(isNum)
  return (
    <Panel title="Scheduler" note="Now">
      <dl className="divide-y divide-line">
        <Line label="Slots in use" value={`${int(l.slots?.active)} of ${int(l.slots?.total)}`} />
        <Line label="Requests waiting" value={int(l.queued ?? 0)} note={waited.length ? `Longest wait so far ${duration(Math.max(...waited))}` : undefined} />
        {isNum(e.preempted) ? <Line label="Slots paused" value={int(e.preempted)} note={isNum(e.preemptions) ? `${int(e.preemptions)} pauses since the engine started, to make room for others` : undefined} /> : null}
      </dl>
      {queue.length ? (
        <div className="mt-2 overflow-x-auto">
          <table className="w-full text-left text-sm">
            <caption className="sr-only">Waiting requests</caption>
            <thead className="text-fg-3"><tr className="border-b border-line"><th className="py-1.5 pr-3 font-normal">Waiting request</th><th className="py-1.5 pr-3 text-right font-normal">Prompt</th><th className="py-1.5 text-right font-normal">Waited</th></tr></thead>
            <tbody className="divide-y divide-line">{queue.map((q, i) => (
              <tr key={i}><td className="py-1.5 pr-3">{q.model ? aliasName(q.model, e.model) : API[q.api ?? ""] ?? q.api ?? "Request"}</td><td className="num py-1.5 pr-3 text-right">{tokens(q.prompt_tokens)}</td><td className="num py-1.5 text-right">{duration(q.waited_s)}</td></tr>
            ))}</tbody>
          </table>
        </div>
      ) : null}
      {pool?.total_cells ? (
        <Bar label="Working memory for conversations" text={`${tokens(pool.used_cells)} of ${tokens(pool.total_cells)} tokens`} total={pool.total_cells} parts={[{ label: "Used", value: pool.used_cells ?? 0, className: "bg-ember" }]}
          note="Shared by all slots (KV pool)" />
      ) : null}
      {slots.length ? (
        <table className="mt-3 w-full text-left text-sm">
          <caption className="sr-only">Context held by each slot</caption>
          <tbody className="divide-y divide-line border-t border-line">{slots.map((s, i) => (
            <tr key={s.id ?? i}><th className="py-1.5 pr-3 font-normal">Slot {(s.id ?? i) + 1}</th><td className="py-1.5 pr-3 text-fg-3">{slotState(s).word}</td><td className="num py-1.5 text-right">{tokens(s.ctx_used ?? 0)} <span className="text-fg-3">of {tokens(s.n_ctx)}</span></td></tr>
          ))}</tbody>
        </table>
      ) : null}
    </Panel>
  )
}

function Bar({ label, text, note, total, parts }: { label: string; text: string; note?: ReactNode; total: number; parts: MeterPart[] }) {
  return (
    <div className="mt-3">
      <p className="flex flex-wrap items-baseline justify-between gap-x-3"><span>{label}</span><span className="num ml-auto text-sm text-fg-2">{text}</span></p>
      <Meter className="my-1.5" total={total} label={`${label}: ${text}`} parts={parts} />
      {note ? <div className="text-sm text-fg-3">{note}</div> : null}
    </div>
  )
}

const CARD = ["bg-gpu0", "bg-gpu1"]

export function Memory({ frame, live }: { frame: Frame; live: boolean }) {
  const hw = frame.hardware, e = frame.engine as EngineInfo, c = frame.conversation ?? {}, [ask, setAsk] = useState(false)
  const budget = isNum(e.conversation_cache_mib) ? e.conversation_cache_mib * MIB : 0, disk = isNum(c.disk_budget) && c.disk_budget > 0 ? c.disk_budget : 0
  const ram = isNum(e.ram_experts_mib) ? e.ram_experts_mib * MIB : 0, files = isNum(c.disk_files) ? c.disk_files : 0

  const clear = async () => {
    const r = (await api.control.cacheClear()) as { conversations?: number; ram_mib?: number; disk_conversations?: number; disk_mib?: number }
    toast(`Cache cleared: ${int(r.conversations)} from memory (${bytes((r.ram_mib ?? 0) * MIB)}), ${int(r.disk_conversations)} from disk (${bytes((r.disk_mib ?? 0) * MIB)})`)
  }

  return (
    <Panel title="Memory" note="Now">
      {(hw?.gpus ?? []).map((g, i) => {
        const p = g.vram_parts ?? {}, used = g.mem_used ?? 0, experts = p.experts ?? 0, kv = p.kv ?? 0, known = experts + kv
        return (
          <Bar key={g.index ?? i} label={`Card ${g.index ?? i}`} text={`${gib(used)} of ${gib(g.mem_total)} GiB`} total={g.mem_total ?? 0}
            parts={[{ label: "Experts", value: known ? experts : used, className: CARD[i % 2] }, { label: "Conversations", value: kv, className: "bg-ember" }, { label: "Other", value: known ? used - known : 0, className: "bg-fg-3" }]}
            note={known ? <Legend items={[["Experts", experts, CARD[i % 2]], ["Conversations", kv, "bg-ember"], ["Other", Math.max(0, used - known), "bg-fg-3"]].flatMap(([label, v, className]) => (v ? [{ label: String(label), value: bytes(v), className: String(className) }] : []))} /> : undefined} />
        )
      })}
      <Bar label="System memory" text={`${gib(hw?.ram_used, 0)} of ${gib(hw?.ram_total, 0)} GiB`} total={hw?.ram_total ?? 0} parts={[{ label: "Used", value: hw?.ram_used ?? 0, className: "bg-ram" }]}
        note={ram ? `${bytes(ram)} of it is set aside for experts` : undefined} />
      <div className="mt-4 border-t border-line pt-1">
        <Bar label="Saved conversations in memory" text={`${bytes(c.bytes)}${budget ? ` of ${bytes(budget)}` : ""}`} total={budget} parts={[{ label: "Used", value: c.bytes ?? 0, className: "bg-read" }]} note={`${int(c.parked)} conversations`} />
        {disk ? <Bar label="Saved conversations on disk" text={`${bytes(c.disk_bytes)} of ${bytes(disk)}`} total={disk} parts={[{ label: "Used", value: isNum(c.disk_bytes) ? c.disk_bytes : 0, className: "bg-read" }]} note={`${int(files)} files`} /> : null}
        <dl className="mt-2 divide-y divide-line">
          {isNum(c.evictions) ? <Line label="Dropped to make room" value={int(c.evictions)} /> : null}
          {isNum(c.refused) && c.refused > 0 ? <Line label="Too large to save" value={int(c.refused)} /> : null}
          {isNum(c.restored) ? <Line label="Last one brought back" value={`${tokens(c.restored)} tokens${isNum(c.restored_ms) ? ` in ${duration(c.restored_ms / 1000)}` : ""}`} /> : null}
        </dl>
        <Button variant="danger" className={cn("mt-3")} disabled={!live} onClick={() => setAsk(true)}>Clear conversation cache</Button>
      </div>
      <Confirm open={ask} onOpenChange={setAsk} title="Clear conversation cache?" action="Clear conversation cache" onConfirm={clear}
        description={`${int(c.parked ?? 0)} conversations in memory${disk ? ` and ${int(files)} files on disk` : ""} are deleted. The next request of each reads its whole prompt again.`} />
    </Panel>
  )
}
