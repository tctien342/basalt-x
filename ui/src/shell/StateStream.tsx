// Shell-owned state stream (plan Task 8): ONE connection for the whole shell
// (src/lib/stateStream.ts). The provider opens it above the routes, exposes
// {frame, status, refused, reopen} to every consumer, and fills the shell's
// own slots — the LiveStatus word and the tab count badge — from the same
// snapshot (the advisor's rule: one derivation, never a second copy).
import { createContext, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from "react"

import type { Metrics } from "@/api/types"
import { getSessionKey } from "@/lib/storage"
import { createStateStream, type StateStream, type StreamStatus } from "@/lib/stateStream"

import { useShellState, type EngineState } from "./shellState"
import type { StateFrame } from "@/features/console/modelControls"

export interface SharedState {
  /** The latest `event: state` frame; null while locked or offline (vanilla parity). */
  frame: StateFrame | null
  status: StreamStatus
  /** A 401 arrived while a key was held: the LockScreen shows its refused variant. */
  refused: boolean
  /** Reopen the stream — e.g. once the LockScreen accepted a key. */
  reopen(): void
}

/**
 * The LiveStatus word from the connection status and the same frame the rest
 * of the console reads: locked/offline/connecting first, then the engine's
 * own states (vanilla topbar `view` semantics, engine level).
 */
export function engineOf(status: StreamStatus, frame: StateFrame | null): { state: EngineState; detail?: string } {
  if (status === "locked") return { state: "locked" }
  if (status === "offline") return { state: "offline" }
  if (status === "connecting" || !frame) return { state: "connecting" }
  const live = frame.live ?? {}
  const models = frame.models ?? []
  const awake = models.filter((m) => m.status?.value === "loaded" && !m.asleep && m.parked_mib == null)
  const anyLoaded = models.some((m) => m.status?.value === "loaded")
  if (live.state === "loading" || live.state === "starting" || frame.startup?.state === "starting") {
    return { state: "loading" }
  }
  if (live.state === "asleep" && awake.length === 0) return { state: "asleep" }
  if (anyLoaded) return { state: "loaded", detail: frame.engine?.model ?? awake[0]?.id }
  return { state: "idle" }
}

const SharedStateContext = createContext<SharedState | null>(null)

export function StateStreamProvider({ children }: { children: ReactNode }): ReactNode {
  const [frame, setFrame] = useState<StateFrame | null>(null)
  const [status, setStatus] = useState<StreamStatus>("connecting")
  const [refused, setRefused] = useState(false)
  const { setStatus: setEngineStatus, setCounts } = useShellState()
  const streamRef = useRef<StateStream | null>(null)
  // The slots are written only when the derived value actually changes: the
  // stream ticks ~1 Hz and a fresh object every tick would re-render the shell.
  const lastEngine = useRef<string>("")
  const lastCount = useRef<number>(-1)

  useEffect(() => {
    const stream = createStateStream({
      onStatus: (next) => {
        setStatus(next)
        if (next === "locked") setRefused(getSessionKey() !== "")
        if (next === "locked" || next === "offline") setFrame(null) // vanilla: no frame while locked/offline
      },
      onState: (next) => {
        setFrame(next)
        const engine = engineOf("live", next)
        const key = `${engine.state}:${engine.detail ?? ""}`
        if (key !== lastEngine.current) {
          lastEngine.current = key
          setEngineStatus(engine)
        }
        // The Requests badge counts active slots; a starting frame has none.
        const count = next.live?.slots?.active ?? 0
        if (count !== lastCount.current) {
          lastCount.current = count
          setCounts(count > 0 ? { monitor: count } : {})
        }
      },
    })
    streamRef.current = stream
    void stream.open()
    return () => {
      stream.close()
      streamRef.current = null
    }
  }, [setEngineStatus, setCounts])

  const value = useMemo<SharedState>(
    () => ({
      frame,
      status,
      refused,
      reopen: () => void streamRef.current?.open(),
    }),
    [frame, status, refused],
  )
  return <SharedStateContext.Provider value={value}>{children}</SharedStateContext.Provider>
}

export function useSharedState(): SharedState {
  const value = useContext(SharedStateContext)
  if (!value) throw new Error("useSharedState must be used inside <StateStreamProvider>")
  return value
}

/** Re-exported for the metrics-typed consumers (RequestsView narrows further). */
export type { Metrics }