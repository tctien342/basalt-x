/** The engine as the whole app sees it: one state stream, its last frame, and what to call the state it is in. */
import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from "react"

import type { Indexing, Metrics, SlotRow } from "@/api/types"
import type { MarkState } from "@/components/mark"
import type { Tone } from "@/components/ui/badge"
import { aliasName, duration, fixed, int, isNum, percent } from "@/lib/format"
import { indexing } from "@/lib/indexing"
import { createCopiesMeter, type CopiesLately } from "./copies-meter"
import { createLoadMeter } from "./load-meter"
import { createPauseLog, type Gaps, type Pause } from "./pause-log"
import { createReadMeter } from "./read-meter"
import { createRecall } from "./recall"
import { createSettler } from "./settle"
import { share } from "@/lib/same"
import { createStateStream, type StateStream, type StreamStatus } from "@/lib/stateStream"

export type Frame = Metrics & { slots?: SlotRow[]; /** Prompt tokens a second over the last few seconds, worked out here from the progress marks: see `read-meter.ts`. */ reading?: number | null; /** What was asked of the 2-bit copies over the last few seconds: see `copies-meter.ts`. */ copies_lately?: CopiesLately | null; /** The pauses seen since this page was opened, oldest first: see `pause-log.ts`. */ pauses?: Pause[] }
/** How fast prompts are read now. The engine's own figure is the mean since the read began, all there is until its second mark. */
export const readSpeed = (f: Frame): number | null | undefined => f.reading ?? f.live.prefill_tok_s_mean

export interface EngineValue {
  /** The last reading. Kept while the connection is down: check `live` before calling it current. */
  frame: Frame | null
  status: StreamStatus
  live: boolean
  /** Prompt tokens each slot read in each of the last 60 seconds, newest last; null before this page was open. */
  reads: (number | null)[][]
  /** The processor's load in each of the last 60 seconds, newest last; null before this page was open. */
  cpu: (number | null)[]
  /** Connect again now, for example after a key was entered. */
  reopen(): void
}

const Context = createContext<EngineValue | null>(null)

export function EngineProvider({ children }: { children: ReactNode }) {
  const [frame, setFrame] = useState<Frame | null>(null), [status, setStatus] = useState<StreamStatus>("connecting")
  const stream = useRef<StateStream | null>(null), [meter] = useState(createReadMeter), [settle] = useState(createSettler), [recall] = useState(createRecall), [reads, setReads] = useState<(number | null)[][]>([])
  const [load] = useState(createLoadMeter), [copies] = useState(createCopiesMeter), [log] = useState(createPauseLog), [cpu, setCpu] = useState<(number | null)[]>([])
  useEffect(() => {
    const s = createStateStream({ onStatus: setStatus, onState: (f) => {
      const now = Date.now(), slots = recall(settle((f as Frame).slots ?? [], now), now)
      meter.push(slots, now); setReads(meter.last60(now))
      load.push(f.hardware?.cpu, now); setCpu(load.last60(now)); copies.push(f.expert_copies, now)
      // every frame is a new one, for the words that tell the time by it, but its parts stay the same as long as they say the same
      const next = { ...f, slots, reading: meter.speed(), copies_lately: copies.lately(), pauses: log.push(f.gaps as Gaps | null) } as Frame
      setFrame((was) => (was ? Object.fromEntries(Object.entries(next).map(([k, v]) => [k, share(was[k as keyof Frame], v)])) as unknown as Frame : next))
    } })
    stream.current = s
    void s.open()
    return () => { s.close(); stream.current = null }
  }, [meter, settle, recall, load, copies, log])
  const reopen = useCallback(() => void stream.current?.open(), [])
  const value = useMemo(() => ({ frame, status, live: status === "live" && frame !== null, reads, cpu, reopen }), [frame, status, reads, cpu, reopen])
  return <Context.Provider value={value}>{children}</Context.Provider>
}

/** For a page that is hidden: while `held`, what is in it sees the engine as it was, and is not drawn with every frame. */
export function EngineHeld({ held, children }: { held: boolean; children: ReactNode }) {
  const now = useContext(Context), [was, setWas] = useState<EngineValue | null>(null)
  if (held !== (was !== null)) { if (!held) setWas(null); else if (now) setWas(now) }
  return <Context.Provider value={held ? was ?? now : now}>{children}</Context.Provider>
}

export function useEngine(): EngineValue {
  const v = useContext(Context)
  if (!v) throw new Error("useEngine needs <EngineProvider>")
  return v
}

/** The search vectors under way, also while they wait; null when there are none, undefined while the engine does not say. */
export const useIndexing = (): Indexing | null | undefined => { const v = useContext(Context); return v?.status === "live" ? v.frame?.live.indexing : undefined }

export interface EngineState { word: string; tone: Tone; busy: boolean; detail: string }

/** The state in one word and one short line. */
export function engineState({ frame, status }: Pick<EngineValue, "frame" | "status">): EngineState {
  const say = (word: string, tone: Tone, detail = "", busy = false): EngineState => ({ word, tone, detail, busy })
  if (status === "locked") return say("Locked", "warn", "Needs an API key")
  if (status === "offline") return say("Offline", "err", "Trying to reconnect")
  if (!frame) return say("Connecting", "neutral")
  const l = frame.live, active = l.slots?.active ?? 0, total = l.slots?.total ?? 0, queued = waiting(l)
  const own = (frame.slots ?? []).filter((s) => s.background).length
  const paused = l.slots?.aside ? `, ${l.slots.aside} paused` : ""
  const load = `${active} of ${total} slots${own ? `, ${own === active ? "all" : own} background` : ""}${queued ? `, ${queued} waiting` : ""}${paused}`
  switch (l.state) {
    case "loading": return say(l.load?.kind === "wake" ? "Waking up" : "Loading", "read", isNum(l.load?.percent) ? `${l.load.percent}%` : "", true)
    case "reading": return say("Reading", "read", load, true)
    case "generating": return say("Generating", "ember", load, true)
    case "asleep": return say("Asleep", "neutral", "Wakes on the next request")
    case "unloaded": return say("No model", "neutral", "Load one to start")
    default: {
      const x = indexing(frame)
      return x ? say("Indexing", "index", `${x.name}, ${percent(x.done, x.total)}`, true) : say("Ready", "ok", `${frame.engine.model ?? ""}${paused}`)
    }
  }
}

/** What the mark in the menu does: it writes when one slot writes, and reads when slots only read. */
export function markState({ frame, status }: Pick<EngineValue, "frame" | "status">): MarkState {
  if (!frame || status === "locked" || status === "offline") return "off"
  const { state } = frame.live, slots = frame.slots ?? []
  if (state === "loading") return "load"
  if (state === "asleep" || state === "unloaded") return "off"
  if (!slots.length) return state === "generating" ? "write" : state === "reading" ? "read" : "idle"
  const tones = slots.map((s) => slotState(s).tone)
  return tones.includes("ember") ? "write" : tones.includes("read") ? "read" : "idle"
}

/** The requests of the user that wait for a slot. The server counts its own waiting work too, but not what stands still. */
export const waiting = (l: Frame["live"]): number => Math.max(0, (l.queued ?? 0) - (l.queue ?? []).filter((q) => q.background && !q.paused).length)

/** A slot in words. */
export function slotState(s: SlotRow): { word: string; tone: Tone; busy: boolean } {
  if (s.held) return { word: "Paused for you", tone: "warn", busy: false }
  if (s.system) return s.is_processing ? { word: "Deciding", tone: "read", busy: true } : { word: "Idle", tone: "neutral", busy: false }
  if (s.tool && s.state === "decoding") return { word: s.tool.calls > 1 ? `Running ${s.tool.calls} tools` : s.tool.name.length > 16 ? "Running a tool" : `Running ${s.tool.name}`, tone: "index", busy: true }
  switch (s.state) {
    case "prefill": return { word: "Reading", tone: "read", busy: true }
    case "decoding": return { word: "Generating", tone: "ember", busy: true }
    case "preempted": return { word: "Paused", tone: "warn", busy: false }
    default: return { word: "Idle", tone: "neutral", busy: false }
  }
}

export const slotRate = (s: SlotRow): string => (s.held ? "" : s.state === "decoding" && s.tool ? s.tool.s < 60 ? `${Math.floor(s.tool.s)} s` : duration(s.tool.s) : s.state === "decoding" ? `${fixed(s.tok_s)} tok/s` : s.state === "prefill" && isNum(s.prompt_tokens) && s.prompt_tokens > 0 ? `${int(((s.prefill_done ?? 0) / s.prompt_tokens) * 100)}% read` : "")
export const slotAlias = (s: SlotRow, frame: Frame | null): string => aliasName(s.model, frame?.engine.model)

/** True for a few seconds after the engine went from loading or waking to up, while this page watched. */
export function useCameUp(state: string | null | undefined): boolean {
  const was = useRef(state), [up, setUp] = useState(false)
  useEffect(() => {
    const down = !state || ["loading", "unloaded", "asleep"].includes(state), came = was.current === "loading" && !down
    if (was.current !== state && (came || down)) setUp(came)
    was.current = state
  }, [state])
  useEffect(() => { if (!up) return; const t = setTimeout(() => setUp(false), 6000); return () => clearTimeout(t) }, [up])
  return up
}
