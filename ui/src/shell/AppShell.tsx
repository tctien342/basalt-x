// The one fullscreen workspace (DESIGN.md §3): glass top bar, the ambient
// layer behind it, routed feature panels in front. The palette and the review
// flows live here — both are shell surfaces, not feature surfaces.
import { useEffect, useRef, useState } from "react"
import { Outlet } from "react-router"

import { FormSheet } from "@/components/FormSheet"
import { ChatOrb } from "@/features/chat/ChatOrb"
import { t } from "@/lib/strings"
import { watchSystemTheme } from "@/lib/theme"

import { CommandPalette, type FlowId } from "./CommandPalette"
import { LegacyHashRedirect } from "./LegacyHashRedirect"
import { ShellStateProvider } from "./shellState"
import { TopBar } from "./TopBar"

export function AppShell() {
  const [paletteOpen, setPaletteOpen] = useState(false)
  const [flow, setFlow] = useState<FlowId | null>(null)
  const paletteTriggerRef = useRef<HTMLButtonElement>(null)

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

  return (
    <ShellStateProvider>
      <div className="relative flex h-dvh flex-col overflow-hidden bg-bg font-sans text-fg">
        <div className="ambient-layer" aria-hidden="true" />
        <LegacyHashRedirect />
        <TopBar onOpenPalette={() => setPaletteOpen(true)} paletteTriggerRef={paletteTriggerRef} />
        {/* 12px vertical / 14px horizontal outer padding (DESIGN.md §3) */}
        <main className="relative z-10 min-h-0 flex-1 overflow-auto p-3 sm:px-3.5">
          <Outlet />
        </main>
        <CommandPalette
          open={paletteOpen}
          onOpenChange={setPaletteOpen}
          triggerRef={paletteTriggerRef}
          onFlow={setFlow}
        />
        <FlowReviewSheet flow={flow} onClose={() => setFlow(null)} />
        {/* the quick ask: the orb is a shell-level floating surface (DESIGN.md §3);
            it hides itself on the /chat route, where the Chat tab is the workspace */}
        <ChatOrb />
      </div>
    </ShellStateProvider>
  )
}

/**
 * A flow entry opens its review surface instead of running on Enter. The real
 * bench/alias panels land with their feature tasks (plan Tasks 6/8); the
 * shell owns palette → review-sheet wiring today.
 */
function FlowReviewSheet({ flow, onClose }: { flow: FlowId | null; onClose(): void }) {
  if (!flow) return null
  const bench = flow === "bench"
  return (
    <FormSheet
      open
      onOpenChange={(open) => {
        if (!open) onClose()
      }}
      title={bench ? t("flow.bench.title") : t("flow.serveAlias.title")}
    >
      <p className="font-mono text-xs leading-relaxed text-fg-3">
        {bench ? t("flow.bench.body") : t("flow.serveAlias.body")}
      </p>
    </FormSheet>
  )
}