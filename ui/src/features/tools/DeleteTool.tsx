import { api } from "@/api/client"
import { Confirm } from "@/components/ui/overlay"
import { toast } from "@/components/ui/toast"
import { errorText } from "@/features/models/domain"
import type { Tool } from "./domain"
import type { Put } from "./List"

/** `gone`: after it was deleted, before anything else hears of it. */
export function DeleteTool({ tool, put, onClose, gone }: { tool: Tool; put: Put; onClose(): void; gone?(): void }) {
  const name = tool.label || tool.name, on = tool.aliases
  return (
    <Confirm open onOpenChange={(o) => { if (!o) onClose() }} title={`Delete ${name}?`} action="Delete tool"
      description={`${on.length ? `${on.join(", ")} ${on.length === 1 ? "loses" : "lose"} it at once.` : "No alias has it on."} You can bring it back right after.`}
      onConfirm={async () => {
        await api.tools.remove(tool.name)
        gone?.()
        put(tool.name, null)
        toast(`Deleted ${name}`, { action: { label: "Undo", run: () => void api.tools.restore(tool.name, tool.rev!).then((r) => put(tool.name, (r as { tool: Tool }).tool), (e) => toast(`Not brought back: ${errorText(e)}`, { tone: "err" })) } })
      }} />
  )
}
