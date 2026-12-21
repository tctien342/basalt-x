// Cmd/Ctrl+K palette (plan Task 1 step 5): its route list is the SAME list
// TabNav and MenuButton render (routes.ts — one source), the theme entry is
// labelled from live theme state, and flow entries open their review surface
// instead of running on Enter. Esc closes and returns focus to the trigger.
import { type ComponentType, useEffect, useRef, type RefObject } from "react"
import { useNavigate } from "react-router"
import {
  IconActivity,
  IconArrowsRightLeft,
  IconContrast,
  IconGauge,
  IconMessage,
  IconNotes,
  IconPlayerPlay,
  IconStack2,
  IconTags,
} from "@tabler/icons-react"

import {
  Command,
  CommandDialog,
  CommandEmpty,
  CommandGroup,
  CommandInput,
  CommandItem,
  CommandList,
} from "@/components/ui/command"
import { t } from "@/lib/strings"
import { nextTheme, useTheme } from "@/lib/theme"

import { TAB_LIST, type TabId } from "./routes"

export type FlowId = "bench" | "serve-alias"

const TAB_ICON: Record<TabId, ComponentType> = {
  overview: IconGauge,
  monitor: IconActivity,
  notes: IconNotes,
  lora: IconStack2,
  aliases: IconTags,
  chat: IconMessage,
}

function KindTag({ kind }: { kind: "tab" | "theme" | "flow" }) {
  return (
    <span className="ml-auto font-mono text-[9px] uppercase tracking-[0.08em] text-fg-3">
      {t(`palette.kind.${kind}`)}
    </span>
  )
}

export function CommandPalette({
  open,
  onOpenChange,
  triggerRef,
  onFlow,
}: {
  open: boolean
  onOpenChange(open: boolean): void
  triggerRef: RefObject<HTMLButtonElement | null>
  onFlow(flow: FlowId): void
}) {
  const navigate = useNavigate()
  const { choice, resolved, cycle } = useTheme()

  // Esc returns focus to the trigger: with a Ctrl+K open, radix would restore
  // focus to whatever held it before (often <body>), so the palette owns the
  // return explicitly — same pattern as the owner-signed preview.
  const wasOpen = useRef(false)
  useEffect(() => {
    if (open) {
      wasOpen.current = true
      return
    }
    if (wasOpen.current) {
      wasOpen.current = false
      triggerRef.current?.focus()
    }
  }, [open, triggerRef])

  return (
    <CommandDialog
      open={open}
      onOpenChange={onOpenChange}
      title={t("palette.title")}
      description={t("palette.description")}
    >
      {/* Command is the cmdk store root — CommandDialog does not provide one. */}
      <Command>
        <CommandInput placeholder={t("palette.placeholder")} />
        <CommandList>
          <CommandEmpty>{t("palette.empty")}</CommandEmpty>
          <CommandGroup heading={t("palette.goTo")}>
            {TAB_LIST.map((meta) => {
              const Icon = TAB_ICON[meta.id]
              return (
                <CommandItem
                  key={meta.id}
                  value={`goto:${meta.id}`}
                  keywords={[meta.id, meta.path]}
                  onSelect={() => {
                    navigate(meta.path)
                    onOpenChange(false)
                  }}
                >
                  <Icon />
                  {t("palette.goToTab", { tab: t(meta.labelKey) })}
                  <KindTag kind="tab" />
                </CommandItem>
              )
            })}
          </CommandGroup>
          <CommandGroup heading={t("palette.flows")}>
            <CommandItem
              value="flow:bench"
              onSelect={() => {
                onFlow("bench")
                onOpenChange(false)
              }}
            >
              <IconPlayerPlay />
              {t("palette.flow.bench")}
              <KindTag kind="flow" />
            </CommandItem>
            <CommandItem
              value="flow:serve-alias"
              onSelect={() => {
                onFlow("serve-alias")
                onOpenChange(false)
              }}
            >
              <IconArrowsRightLeft />
              {t("palette.flow.serveAlias")}
              <KindTag kind="flow" />
            </CommandItem>
          </CommandGroup>
          <CommandGroup heading={t("palette.themeGroup")}>
            <CommandItem
              value="theme:cycle"
              onSelect={() => {
                cycle()
                onOpenChange(false)
              }}
            >
              <IconContrast />
              {t("palette.theme", {
                from: choice === "auto" ? `auto (${resolved})` : choice,
                to: nextTheme(choice),
              })}
              <KindTag kind="theme" />
            </CommandItem>
          </CommandGroup>
        </CommandList>
        <div className="border-t border-border-line px-3.5 py-2 font-mono text-[9.5px] text-fg-3">
          {t("palette.hint")}
        </div>
      </Command>
    </CommandDialog>
  )
}
