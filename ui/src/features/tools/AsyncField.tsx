import { Switch } from "@/components/ui/fields"
import { cn } from "cn"
import { ASYNC } from "./domain"

/** The switch of a tool or skill whose calls may go on beside the reply. */
export function AsyncField({ on, set, className }: { on: boolean; set(on: boolean): void; className?: string }) {
  return (
    <div className={cn("flex items-start gap-3", className)}>
      <Switch label={ASYNC.name} checked={on} onCheckedChange={set} className="mt-0.5" />
      <div className="min-w-0"><p className="font-medium">{ASYNC.name}</p><p className="text-sm text-pretty text-fg-3">{ASYNC.about}</p></div>
    </div>
  )
}
