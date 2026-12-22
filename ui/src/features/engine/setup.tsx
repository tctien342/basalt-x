import { IconCopy } from "@tabler/icons-react"
import { cn } from "cn"

import { api } from "@/api/client"
import type { Frame } from "@/app/engine"
import { IconButton } from "@/components/ui/button"
import { Panel } from "@/components/ui/panel"
import { usePoll } from "@/lib/usePoll"
import { copyText } from "./copy"
import { setupGroups, wideFromLog, type Fact } from "./info"

export function Setup({ frame }: { frame: Frame }) {
  // the widest "max" thinking is only said in the log, at the engine's start
  const log = usePoll("engine-start-log", () => api.logs({ limit: 500 }), { intervalMs: 600_000 })
  const groups = setupGroups(frame, wideFromLog(log.data?.lines ?? [], frame.gaps?.engine_start))
  const address: Fact = { label: "Address", value: location.host, hint: "Point clients here." }
  return (
    <Panel title="How it is set up" note="Read from the running engine">
      <div className="columns-1 gap-x-10 lg:columns-2">
        {groups.map((g) => (
          <section key={g.title} className="mb-5 break-inside-avoid last:mb-0">
            <h3 className="border-b border-line pb-1.5 font-medium text-fg-2">{g.title}</h3>
            <dl className="divide-y divide-line">
              {(g.title === "Machine" ? [...g.facts, address] : g.facts).map((f) => (
                <div key={f.label} className="flex flex-wrap items-baseline justify-between gap-x-4 py-2">
                  <dt>{f.label}</dt>
                  <dd className={cn("num ml-auto max-w-full text-right font-medium break-words", f.mono && "font-mono text-sm")}>
                    {f.value}
                    {f.label === "Address" || f.mono ? <IconButton label={`Copy ${f.label.toLowerCase()}`} size="sm" className="-my-1 ml-1" onClick={() => void copyText(f.value, `${f.label} copied`)}><IconCopy /></IconButton> : null}
                  </dd>
                  {f.hint ? <dd className="w-full text-sm text-pretty text-fg-3">{f.hint}</dd> : null}
                </div>
              ))}
            </dl>
          </section>
        ))}
      </div>
    </Panel>
  )
}
