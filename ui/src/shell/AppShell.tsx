// The one fullscreen workspace (DESIGN.md §3): glass top bar, the ambient
// layer behind it, routed feature panels in front. The palette, the lock
// screen, the bench panel and the share card are shell surfaces (Task 8):
// the state stream is opened once here, and bench/share live in ONE
// console-owned flow object — a result, a "Run again" or a menu entry all
// transition through it (no independent booleans).
import { useEffect, useRef, useState } from "react"
import { Outlet } from "react-router"

import { FormSheet } from "@/components/FormSheet"
import type { BenchResult } from "@/features/console/bench"
import { readBenchResult } from "@/features/console/bench"
import { BenchPanel } from "@/features/console/BenchPanel"
import type { BenchCardData, ShareCardData } from "@/features/console/card"
import { LockScreen } from "@/features/console/LockScreen"
import { rigOf, shareDataOf } from "@/features/console/modelControls"
import { ShareCard } from "@/features/console/ShareCard"
import { ChatOrb } from "@/features/chat/ChatOrb"
import { t } from "@/lib/strings"
import { watchSystemTheme } from "@/lib/theme"

import { CommandPalette, type FlowId } from "./CommandPalette"
import { LegacyHashRedirect } from "./LegacyHashRedirect"
import { ShellStateProvider } from "./shellState"
import { StateStreamProvider, useSharedState } from "./StateStream"
import { TopBar } from "./TopBar"

/** The console's one overlay flow: nothing, the bench panel, or a share card. */
type ConsoleFlow = { kind: "none" } | { kind: "bench" } | { kind: "card"; card: ShareCardData }

const benchCardOf = (result: BenchResult): BenchCardData => ({
  kind: "bench",
  bench: result,
  model: result.model,
  gpu: result.gpu,
  cpu: result.cpu,
  build: result.build,
})

export function AppShell() {
  return (
    <ShellStateProvider>
      <StateStreamProvider>
        <Workspace />
      </StateStreamProvider>
    </ShellStateProvider>
  )
}

function Workspace() {
  const [paletteOpen, setPaletteOpen] = useState(false)
  const [aliasReview, setAliasReview] = useState(false)
  const [consoleFlow, setConsoleFlow] = useState<ConsoleFlow>({ kind: "none" })
  const paletteTriggerRef = useRef<HTMLButtonElement>(null)
  const { frame } = useSharedState()

  useEffect(() => {
    watchSystemTheme()
  }, [])

  // Cmd/Ctrl+K toggles the palette from anywhere (plan Task 1 step 5).
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "k") {
        event.preventDefault()
        setPaletteOpen((open) => !open)
      }
    }
    window.addEventListener("keydown", onKey)
    return () => window.removeEventListener("keydown", onKey)
  }, [])

  // A bench entry shows the saved result card when one exists (vanilla
  // BTBench.open: saved && !fresh → the card); "Run again" is always fresh.
  const openBench = (fresh = false): void => {
    const saved = fresh ? null : readBenchResult()
    setConsoleFlow(saved ? { kind: "card", card: benchCardOf(saved) } : { kind: "bench" })
  }

  const openBest = (): void => {
    const data = shareDataOf(frame)
    if (data) setConsoleFlow({ kind: "card", card: { kind: "best", ...data } })
  }

  const onFlow = (flow: FlowId): void => {
    if (flow === "bench") openBench()
    else setAliasReview(true)
  }

  return (
    <div className="relative flex h-dvh flex-col overflow-hidden bg-bg font-sans text-fg">
      <div className="ambient-layer" aria-hidden="true" />
      <LegacyHashRedirect />
      <TopBar
        onOpenPalette={() => setPaletteOpen(true)}
        paletteTriggerRef={paletteTriggerRef}
        onOpenBench={() => openBench()}
        onShareBest={openBest}
      />
      {/* 12px vertical / 14px horizontal outer padding (DESIGN.md §3) */}
      <main className="relative z-10 min-h-0 flex-1 overflow-auto p-3 sm:px-3.5">
        <Outlet />
      </main>
      <CommandPalette
        open={paletteOpen}
        onOpenChange={setPaletteOpen}
        triggerRef={paletteTriggerRef}
        onFlow={onFlow}
      />
      {aliasReview ? (
        <FormSheet
          open
          onOpenChange={(open) => {
            if (!open) setAliasReview(false)
          }}
          title={t("flow.serveAlias.title")}
        >
          <p className="font-mono text-xs leading-relaxed text-fg-3">{t("flow.serveAlias.body")}</p>
        </FormSheet>
      ) : null}
      <LockScreen />
      {consoleFlow.kind === "bench" ? (
        <BenchPanel
          rig={rigOf(frame)}
          onClose={() => setConsoleFlow({ kind: "none" })}
          onResult={(result) => setConsoleFlow({ kind: "card", card: benchCardOf(result) })}
        />
      ) : null}
      {consoleFlow.kind === "card" ? (
        <ShareCard
          data={consoleFlow.card}
          onClose={() => setConsoleFlow({ kind: "none" })}
          onAgain={
            consoleFlow.card.kind === "bench" ? () => setConsoleFlow({ kind: "bench" }) : undefined
          }
        />
      ) : null}
      {/* the quick ask: the orb is a shell-level floating surface (DESIGN.md §3);
          it hides itself on the /chat route, where the Chat tab is the workspace */}
      <ChatOrb />
    </div>
  )
}