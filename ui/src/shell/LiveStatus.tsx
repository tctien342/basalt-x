// Live status right of the nav (DESIGN.md §3/§9): square indicator + word,
// never colour alone. The shell fills it from the state stream later; with no
// data source wired it honestly reads OFFLINE.
import { cn } from "cn"

import { t, type StringKey } from "@/lib/strings"

import { useShellState, type EngineState } from "./shellState"

const STATE_WORD: Record<EngineState, StringKey> = {
  offline: "ui.offline",
  connecting: "ui.connecting",
  loaded: "ui.loaded",
  error: "ui.failed",
}

const STATE_SQUARE: Record<EngineState, string> = {
  offline: "bg-err",
  connecting: "bg-info",
  loaded: "bg-ok live-pulse", // the breath only runs while something is live
  error: "bg-err",
}

export function LiveStatus() {
  const { status } = useShellState()
  return (
    <span
      role="status"
      aria-label={t("shell.status.label")}
      className="flex items-center gap-[7px] font-mono text-[10px] font-medium uppercase tracking-[0.08em] text-fg-2"
    >
      <i aria-hidden="true" className={cn("size-2 rounded-[2px]", STATE_SQUARE[status.state])} />
      {t(STATE_WORD[status.state])}
      {status.detail ? <span className="normal-case text-fg-3">· {status.detail}</span> : null}
    </span>
  )
}