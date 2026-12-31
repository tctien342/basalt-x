import { Line } from "@/features/overview/first"
import { ENDLESS } from "./context"

/** What a client outside the console needs for an alias without an end. Read on 30 December 2026: Claude Code in its documentation (env-vars, model-config), pi in its own (settings, models.json), Codex in its source (models-manager/src/model_info.rs). */
export function ClientSetup({ model }: { model: string }) {
  return (
    <section aria-labelledby="client-setup" className="grid gap-3 border-t border-line pt-4">
      <div>
        <h3 id="client-setup" className="font-medium">Set your client too</h3>
        <p className="mt-1 text-sm text-pretty text-fg-2">Set its context size to the highest value it takes and turn its automatic compaction off. Else the client shortens the conversation itself, and what it leaves out never gets here. The chat of this page needs nothing.</p>
      </div>
      <Line label="Claude Code, when you start it" text={`CLAUDE_CODE_MAX_CONTEXT_TOKENS=${ENDLESS} DISABLE_AUTO_COMPACT=1 claude --model ${model || "NAME"}`} done="Command copied" />
      <Line label="pi, in the entry of this model in ~/.pi/agent/models.json" text={`"contextWindow": ${ENDLESS}`} done="Setting copied" />
      <Line label="pi, in ~/.pi/agent/settings.json" text={'"compaction": { "enabled": false }'} done="Setting copied" />
      <p className="text-sm text-pretty text-fg-3">Codex cannot be set this way: for a model it does not know it assumes 272K at most and compacts at nine tenths of that, whatever its config.toml says. It works, but the client's own summary then stands for the older messages.</p>
    </section>
  )
}
