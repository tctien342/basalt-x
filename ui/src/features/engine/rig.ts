/** What a benchmark or a shared picture says about where it was measured, and the best speeds so far. */
import type { Frame } from "@/app/engine"
import { isNum } from "@/lib/format"
import type { Rig } from "./bench"
import { cardNames, models, shortCpu, type EngineInfo } from "./info"

export function rig(f: Frame): Rig & { ready: boolean; others: number } {
  const e = f.engine as EngineInfo, list = models(f), ram = f.hardware?.ram_total
  const model = list.length ? list.find((m) => m.status?.value === "loaded" && !m.asleep)?.id : e.model
  const state = f.live.state ?? "", busy = state === "reading" || state === "generating"
  const memory = (f.hardware?.gpus ?? []).map((g) => Math.round((g.mem_total ?? 0) / 1024 ** 3)), each = new Set(memory).size === 1
  return {
    model: model ?? "",
    ready: !!model && !["asleep", "unloaded", "loading"].includes(state),
    others: Math.max((f.live.slots?.active ?? 0) + (f.live.queued ?? 0), busy ? 1 : 0),
    gpu: [cardNames(f), memory.length && memory.every(Boolean) ? `${each ? memory[0] : memory.join(" + ")} GB${each && memory.length > 1 ? " each" : ""}` : ""].filter(Boolean).join(", "),
    cpu: [shortCpu(f.hardware_static?.cpu_name), isNum(ram) && ram > 0 ? `${Math.round(ram / 1024 ** 3)} GB RAM` : ""].filter(Boolean).join(", "),
    build: [e.version ? `v${String(e.version).replace(/^v/, "")}` : "", e.commit && e.commit !== "unknown" ? e.commit : ""].filter(Boolean).join(" · "),
  }
}

export interface Best { rate: number; tokens: number | null; time: number | null; recent?: boolean }

/** The server's best; for prompt reading without one, the fastest real read among the listed requests. */
export function bests(f: Frame): { decode: Best | null; prefill: Best | null } {
  const b = f.best ?? {}
  const one = (r: typeof b.decode, tokens: unknown): Best | null => (r && isNum(r.tok_s) ? { rate: r.tok_s, tokens: isNum(tokens) ? tokens : null, time: r.time ?? null } : null)
  let prefill = one(b.prefill, b.prefill?.read_tokens)
  if (!prefill) {
    for (const r of f.requests) {
      const read = (Number(r.prompt_tokens) || 0) - (Number(r.reused) || 0), ms = Number(r.prompt_ms)
      // a shorter read says nothing about the reading speed
      if (read < 512 || !(ms > 0)) continue
      const rate = read / (ms / 1000)
      if (!prefill || rate > prefill.rate) prefill = { rate, tokens: read, time: r.time ?? null, recent: true }
    }
  }
  return { decode: one(b.decode, b.decode?.output_tokens), prefill }
}
