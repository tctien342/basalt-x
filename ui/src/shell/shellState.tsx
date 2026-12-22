// Shell-wide live state: the engine status word and the tab badge counts.
// The shell owns the slots; the data layer (state stream / features) fills
// them later — nothing here invents its own polling (plan Global Constraints).
import { createContext, useContext, useMemo, useState, type ReactNode } from "react"

import type { TabId } from "./routes"

export type EngineState =
  | "offline"
  | "connecting"
  | "loading"
  | "loaded"
  | "asleep"
  | "idle"
  | "locked"
  | "error"

export interface ShellStatus {
  state: EngineState
  /** Optional mono suffix, e.g. the listen address ("LOADED · :8080"). */
  detail?: string
}

export type TabCounts = Partial<Record<TabId, number>>

export interface ShellStateValue {
  status: ShellStatus
  counts: TabCounts
  setStatus(status: ShellStatus): void
  setCounts(counts: TabCounts): void
}

const ShellStateContext = createContext<ShellStateValue | null>(null)

export function ShellStateProvider({
  children,
  initialStatus,
  initialCounts,
}: {
  children: ReactNode
  initialStatus?: ShellStatus
  initialCounts?: TabCounts
}) {
  const [status, setStatus] = useState<ShellStatus>(initialStatus ?? { state: "offline" })
  const [counts, setCounts] = useState<TabCounts>(initialCounts ?? {})
  const value = useMemo<ShellStateValue>(
    () => ({ status, counts, setStatus, setCounts }),
    [status, counts],
  )
  return <ShellStateContext.Provider value={value}>{children}</ShellStateContext.Provider>
}

export function useShellState(): ShellStateValue {
  const value = useContext(ShellStateContext)
  if (!value) throw new Error("useShellState must be used inside <ShellStateProvider>")
  return value
}