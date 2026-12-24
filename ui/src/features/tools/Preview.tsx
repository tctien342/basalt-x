/** The tool from the model's side: the line it reads and a call it writes. */
import { Panel } from "@/components/ui/panel"
import { exampleCall, promptLine, type ToolDraft } from "./domain"

const box = "m-0 rounded-md bg-raised px-3 py-2 font-mono text-xs leading-5 whitespace-pre-wrap text-fg-2 [overflow-wrap:anywhere]"

export function Preview({ draft, values }: { draft: ToolDraft; values: Record<string, string> }) {
  return (
    <Panel title="As the model has it">
      <p className="mb-1 text-sm text-fg-3">In the prompt of every alias that has it</p>
      <pre className={box}>{promptLine(draft)}</pre>
      <p className="mt-3 mb-1 text-sm text-fg-3">How it calls it</p>
      <pre className={box}>{exampleCall(draft, values)}</pre>
    </Panel>
  )
}
