/**
 * The running-operation strip (vanilla #lr-op): one status line plus the
 * operation's step list, coloured by state — running accent, failed err,
 * done ok (lora.css's .lr-op levels, tokens only).
 */

import { cn } from "cn"

import { opLine, type LoraOperation } from "./domain"

export function OperationStrip({ op }: { op: LoraOperation | null | undefined }) {
  if (!op) return null
  const state = op.state ?? ""
  return (
    <div
      role="status"
      data-state={state}
      className={cn(
        "rounded-lg border px-3 py-2.5 font-mono text-xs leading-relaxed",
        state === "running" && "border-accent/50 text-accent",
        state === "failed" && "border-err/60 bg-err/5 text-err",
        state === "done" && "border-ok/40 text-ok",
        state !== "running" && state !== "failed" && state !== "done" && "border-border-line bg-surface text-fg-2",
      )}
    >
      <div>{opLine(op)}</div>
      {(op.steps?.length ?? 0) > 0 && (
        <ol className="mt-1.5 list-decimal space-y-0.5 ps-6 text-fg-3">
          {op.steps?.map((s, i) => (
            <li key={i}>{s}</li>
          ))}
        </ol>
      )}
    </div>
  )
}
