// The Share menu (port of serve/web/topbar.js's sharePop + share.js entry):
// "Best this session" opens the best-since-start card, "Benchmark" opens the
// bench. Both land on the console-owned flow in AppShell — this menu only
// offers them.
import { useState } from "react"

import { Button } from "@/components/ui/button"
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover"
import { t } from "@/lib/strings"
import { useSharedState } from "@/shell/StateStream"

import { shareDataOf } from "./modelControls"

export function ShareMenu({ onBest, onBench }: { onBest(): void; onBench(): void }) {
  const { frame } = useSharedState()
  const [open, setOpen] = useState(false)
  // Vanilla: the Best entry needs a loaded model with a measured speed.
  const can = !!shareDataOf(frame)
  return (
    <Popover open={open} onOpenChange={setOpen}>
      <PopoverTrigger asChild>
        <Button variant="outline" size="sm" className="font-mono text-[10px] font-medium uppercase tracking-[0.08em]">
          {t("topbar.share")}
        </Button>
      </PopoverTrigger>
      <PopoverContent align="end" className="w-[200px] gap-0 p-1.5">
        <button
          type="button"
          disabled={!can}
          title={can ? undefined : t("topbar.shareNeeds")}
          onClick={() => {
            setOpen(false)
            onBest()
          }}
          className="w-full rounded-[7px] px-2.5 py-2 text-left text-[11px] text-fg-2 hover:bg-surface-2 hover:text-fg disabled:opacity-45 disabled:hover:bg-transparent"
        >
          {t("topbar.bestSession")}
        </button>
        <button
          type="button"
          onClick={() => {
            setOpen(false)
            onBench()
          }}
          className="w-full rounded-[7px] px-2.5 py-2 text-left text-[11px] text-fg-2 hover:bg-surface-2 hover:text-fg"
        >
          {t("topbar.bench")}
        </button>
      </PopoverContent>
    </Popover>
  )
}