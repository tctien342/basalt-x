import { IconCopy } from "@tabler/icons-react"
import { cn } from "cn"

import type { Frame } from "@/app/engine"
import { IconButton } from "@/components/ui/button"
import { copyText } from "./copy"
import { machineFacts, type Fact } from "./info"

/** What runs and on which hardware, read from the running engine. What a setting says is not repeated here. */
export function MachineFacts({ frame }: { frame: Frame }) {
  const address: Fact = { label: "Address", value: location.host, hint: "Point clients here." }
  return (
    <dl className="grid gap-x-10 lg:grid-cols-2">
      {[...machineFacts(frame), address].map((f) => (
        <div key={f.label} className="flex flex-wrap content-start items-baseline justify-between gap-x-4 border-b border-line py-2">
          <dt>{f.label}</dt>
          <dd className={cn("num ml-auto max-w-full text-right font-medium break-words", f.mono && "font-mono text-sm")}>
            {f.value}
            {f.label === "Address" || f.mono ? <IconButton label={`Copy ${f.label.toLowerCase()}`} size="sm" className="-my-1 ml-1" onClick={() => void copyText(f.value, `${f.label} copied`)}><IconCopy /></IconButton> : null}
          </dd>
          {f.hint ? <dd className="w-full text-sm text-pretty text-fg-3">{f.hint}</dd> : null}
        </div>
      ))}
    </dl>
  )
}
