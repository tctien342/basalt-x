// Which alias writes backgrounds: the choice, with its avatar, and what is said when the chosen one is gone.
import { cn } from "cn"

import { Avatar } from "@/components/avatar"
import { Select } from "@/components/ui/select"
import { api } from "@/api/client"
import { baseOf, modelLooks, modelOf } from "@/features/chat/store"
import { lookOf } from "@/lib/avatar"
import { aliasName } from "@/lib/format"
import { usePoll } from "@/lib/usePoll"

/** The aliases that may write; empty until the server has said. */
export function useWriters() {
  const got = usePoll("thinking-models", async () => (await api.models()).data ?? [], { intervalMs: 60_000 }).data
  return (got ?? []).map(modelOf)
}

/** `value`: an alias, or null for the base model. `gone`: the name of the chosen one when it is not there any more; `writer` does it then. */
export function WrittenBy({ label = "Written by", value, writer, gone, onChange, disabled, className }: { label?: string; value: string | null; writer: string; gone: string | null; /** The alias, null for the base model; and its id in any case. */ onChange(alias: string | null, id: string): void; disabled?: boolean; className?: string }) {
  const models = useWriters(), base = baseOf(models), at = value ?? base ?? writer, name = (id: string) => (id === base ? "Base model" : aliasName(id, base))
  return (
    <div className={cn("min-w-0", className)}>
      <div className="flex min-w-0 items-center gap-2 text-sm">
        <span className="shrink-0 text-fg-3">{label}</span>
        <span className="flex min-w-0 flex-1 items-center gap-1.5"><Avatar look={lookOf(modelLooks(models), gone ? writer : at)} size={20} />
          <Select aria-label={label} value={at} placeholder={name(at)} disabled={disabled} onChange={(v) => onChange(v === base ? null : v, v)} className="h-8 min-w-0 flex-1 text-sm"
            options={models.map((m) => ({ value: m.id, title: name(m.id) }))} /></span>
      </div>
      {gone ? <p role="status" className="mt-1 text-sm text-warn">{aliasName(gone, base)} is not there any more; {writer === base ? "the base model" : name(writer)} writes instead.</p> : null}
    </div>
  )
}
