/** The engine as the whole app sees it: one state stream, its last frame, and what to call the state it is in. */
import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from "react"

import type { Metrics, SlotRow } from "@/api/types"
import type { Tone } from "@/components/ui/badge"
import { aliasName, fixed, int, isNum } from "@/lib/format"
import { createStateStream, type StateStream, type StreamStatus } from "@/lib/stateStream"

export type Frame = Metrics & { slots?: SlotRow[] }

export interface EngineValue {
  /** The last reading. Kept while the connection is down: check `live` before calling it current. */
  frame: Frame | null
  status: StreamStatus
  live: boolean
  /** Connect again now, for example after a key was entered. */
  reopen(): void
}

const Context = createContext<EngineValue | null>(null)

export function EngineProvider({ children }: { children: ReactNode }) {
  const [frame, setFrame] = useState<Frame | null>(null), [status, setStatus] = useState<StreamStatus>("connecting")
  const stream = useRef<StateStream | null>(null)
  useEffect(() => {
    const s = createStateStream({ onStatus: setStatus, onState: (f) => setFrame(f as Frame) })
    stream.current = s
    void s.open()
    return () => { s.close(); stream.current = null }
  }, [])
  const reopen = useCallback(() => void stream.current?.open(), [])
  const value = useMemo(() => ({ frame, status, live: status === "live" && frame !== null, reopen }), [frame, status, reopen])
  return <Context.Provider value={value}>{children}</Context.Provider>
}

export function useEngine(): EngineValue {
  const v = useContext(Context)
  if (!v) throw new Error("useEngine needs <EngineProvider>")
  return v
}

export interface EngineState { word: string; tone: Tone; busy: boolean; detail: string }

/** The state in one word and one short line. */
export function engineState({ frame, status }: Pick<EngineValue, "frame" | "status">): EngineState {
  const say = (word: string, tone: Tone, detail = "", busy = false): EngineState => ({ word, tone, detail, busy })
  if (status === "locked") return say("Locked", "warn", "Needs an API key")
  if (status === "offline") return say("Offline", "err", "Trying to reconnect")
  if (!frame) return say("Connecting", "neutral")
  const l = frame.live, active = l.slots?.active ?? 0, total = l.slots?.total ?? 0, queued = l.queued ?? 0
  const load = `${active} of ${total} slots${queued ? `, ${queued} waiting` : ""}`
  switch (l.state) {
    case "loading": return say(l.load?.kind === "wake" ? "Waking up" : "Loading", "read", isNum(l.load?.percent) ? `${l.load.percent}%` : "", true)
    case "reading": return say("Reading", "read", load, true)
    case "generating": return say("Generating", "ember", load, true)
    case "asleep": return say("Asleep", "neutral", "Wakes on the next request")
    case "unloaded": return say("No model", "neutral", "Load one to start")
    default: return say("Ready", "ok", frame.engine.model ?? "")
  }
}

/** A slot in words. */
export function slotState(s: SlotRow): { word: string; tone: Tone; busy: boolean } {
  switch (s.state) {
    case "prefill": return { word: "Reading", tone: "read", busy: true }
    case "decoding": return { word: "Generating", tone: "ember", busy: true }
    case "preempted": return { word: "Paused", tone: "warn", busy: false }
    default: return { word: "Idle", tone: "neutral", busy: false }
  }
}

export const slotRate = (s: SlotRow): string => (s.state === "decoding" ? `${fixed(s.tok_s)} tok/s` : s.state === "prefill" && isNum(s.prompt_tokens) && s.prompt_tokens > 0 ? `${int(((s.prefill_done ?? 0) / s.prompt_tokens) * 100)}% read` : "")
export const slotAlias = (s: SlotRow, frame: Frame | null): string => aliasName(s.model, frame?.engine.model)
