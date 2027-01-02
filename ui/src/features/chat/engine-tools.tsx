// The tools that the engine ran itself for a reply (serve/system_tools.py), each where it stands between the thinking: a line in words, and on a click what it was given and what came of it.
import { useMemo, useState, type ReactNode } from "react"
import { IconAlertTriangle, IconBook2, IconBrain, IconCalculator, IconChevronRight, IconClock, IconCode, IconFileText, IconNotebook, IconPencil, IconPhoto, IconSearch, IconSend, IconTerminal2, IconTool, IconWorld } from "@tabler/icons-react"
import { cn } from "cn"

import type { PrivateCall, PrivateStep } from "@/api/types"
import { Button } from "@/components/ui/button"
import { LookedUpList, useLookedUp } from "@/features/knowledge/LookedUp"
import { Given, Output } from "@/features/requests/Content"
import { gist, pieces, toolName } from "@/features/requests/trace"
import { duration } from "@/lib/format"
import { useNow } from "@/lib/useNow"
import { waitingOf } from "@/lib/waiting"
import { Orb } from "./orb"
import { SaidHere } from "./stacks"

/** Icon, what it says while it runs, and after it. What it was about stands behind. */
const KINDS: [RegExp, ReactNode, string, string][] = [
  [/^bash$/, <IconTerminal2 />, "Running", "Ran"],
  [/^python$/, <IconCode />, "Running Python", "Ran Python"],
  [/^magic_call$/, <IconCode />, "Running a script", "Ran a script"],
  [/^read$/, <IconFileText />, "Reading", "Read"],
  [/^grep$/, <IconSearch />, "Searching the files for", "Searched the files for"],
  [/^write$/, <IconPencil />, "Writing", "Wrote"],
  [/^edit$/, <IconPencil />, "Changing", "Changed"],
  [/^send_file$/, <IconSend />, "Handing over", "Handed over"],
  [/^(?:view|look|zoom)/, <IconPhoto />, "Looking at the picture", "Looked at the picture"],
  [/^web_search$/, <IconWorld />, "Searching the web for", "Searched the web for"],
  [/^web_/, <IconWorld />, "Reading", "Read"],
  [/^load_skill$/, <IconBook2 />, "Loading the skill", "Loaded the skill"],
  [/^read_skill_file$/, <IconBook2 />, "Reading from the skill", "Read from the skill"],
  [/^search_(?:knowledge|notes)$/, <IconSearch />, "Looking up", "Looked up"],
  [/note|find_project/, <IconNotebook />, "Working on the notes", "Worked on the notes"],
  [/^calculate$/, <IconCalculator />, "Calculating", "Calculated"],
  [/^datetime$/, <IconClock />, "Looking at the clock", "Looked at the clock"],
  [/^set_thinking$/, <IconBrain />, "Changing how much it thinks", "Changed how much it thinks"],
]
/** A call in words. A tool that is not known here, such as one of the owner's, goes by its name. */
export function wordsFor(call: Pick<PrivateCall, "tool" | "args">, live: boolean): { icon: ReactNode; said: string; about: string } {
  const name = toolName(call.tool), kind = KINDS.find(([is]) => is.test(name)), about = name === "python" || name === "magic_call" ? "" : gist(call.args)
  return kind ? { icon: kind[1], said: live ? kind[2] : kind[3], about } : { icon: <IconTool />, said: `${live ? "Running" : "Ran"} ${name.replaceAll("_", " ")}`, about }
}

function Call({ call, ms, live, began }: { call: PrivateCall; ms: number | null; live: boolean; began: number }) {
  const [open, setOpen] = useState(false), { icon, said, about } = wordsFor(call, live), failed = call.ok === false, now = useNow(live ? 1 : 3600), so = Math.round(now - began)
  return (
    <div className="chat-step min-w-0">
      <button type="button" aria-expanded={open} onClick={() => setOpen(!open)} className={cn("flex min-h-7.5 w-full min-w-0 items-center gap-2 rounded-sm text-left text-base text-fg-2 transition-colors hover:text-fg [&_svg]:size-4 [&_svg]:shrink-0", failed && "text-err hover:text-err")}>
        {live ? <Orb state="tool" size={18} className="-ml-px" /> : <span aria-hidden="true" className={cn("shrink-0", !failed && "text-fg-3")}>{failed ? <IconAlertTriangle /> : icon}</span>}
        <span className="shrink-0">{said}{live && !about ? "…" : ""}</span>
        {about ? <span className="min-w-0 truncate font-mono text-sm text-fg-3" title={about}>{about}</span> : null}
        <IconChevronRight aria-hidden="true" className={cn("text-fg-3 transition-transform", open && "rotate-90")} />
        <span className="num ml-auto shrink-0 pl-2 text-sm text-fg-3">{failed ? "failed" : live ? (so > 1 ? `${so} s` : "") : ms === null && call.result === undefined ? "stopped" : ms !== null && ms >= 100 ? duration(ms / 1000) : ""}</span>
      </button>
      {open ? (
        <div className="mt-1 mb-2 ml-2 grid gap-2.5 border-l border-line pl-4">
          <Given name={call.tool} raw={call.args} />
          {call.result !== undefined ? <Output label={failed ? "What went wrong" : "Result"} text={call.result} cut={call.cut} /> : live ? <p className="text-sm text-fg-3">The result comes when it is done.</p> : null}
        </div>
      ) : null}
    </div>
  )
}

function Batch({ step, record, live, began }: { step: PrivateStep; record: string; live: boolean; began: number }) {
  const { calls: found } = useLookedUp(record)
  return (
    <div className="min-w-0">
      {step.calls.map((c, i) => <Call key={i} call={c} ms={step.calls.length > 1 && step.ms !== null ? 0 : step.ms} live={live} began={began} />)}
      <LookedUpList calls={found} className="mt-1 mb-2 pl-6" />
    </div>
  )
}

/** So many of the last ones stay in sight once a long reply is done. */
const LAST = 6

/** The thinking of a reply and its tools in their order. `thinks` draws a piece of the thinking; `running`: the reply has not begun its answer; `open`: it is still being written, so a job may run on; `from`, `to`: when this part of it began and ended, on the clock of the steps, where that is known. */
export function Worked({ reasoning, steps, from, to, running, open, thinks }: { reasoning: string; steps: PrivateStep[]; from?: number; to?: number; running: boolean; open: boolean; thinks(p: { text: string; seconds?: number; running: boolean }): ReactNode }) {
  const list = useMemo(() => pieces({ reasoning, steps, first_token_s: from, wrote_s: to }), [reasoning, steps, from, to]), [all, setAll] = useState(false), [seen] = useState(() => new Map<PrivateStep["at_s"], number>())
  const end = list.at(-1), hide = !all && !running && list.length > LAST + 3 ? list.length - LAST : 0
  // the clock of the page: the server's step says only when it began in the reply
  for (const s of steps) if (!seen.has(s.at_s)) seen.set(s.at_s, Date.now() / 1000)
  return (
    <div className="flex min-w-0 flex-col gap-0.5">
      {hide ? <Button size="sm" variant="ghost" className="mb-1 -ml-2.5 w-fit" onClick={() => setAll(true)}>Show {hide} earlier steps</Button> : null}
      {list.map((p, i) => {
        if (p.kind === "own" && p.step.user) return <SaidHere key={i} texts={p.step.user} />
        if (i < hide) return null
        const last = running && i === list.length - 1
        return p.kind === "own" ? <Batch key={i} step={p.step} record={p.record} live={open && p.step.ms === null} began={seen.get(p.step.at_s)!} />
          : <div key={i}>{thinks({ text: last ? p.text + (waitingOf(reasoning).now ? `\n\n⏳ Running · ${waitingOf(reasoning).now}` : "") : p.text, seconds: p.seconds ?? undefined, running: last })}</div>
      })}
      {running && end?.kind === "own" && end.step.ms !== null ? thinks({ text: "", running: true }) : null}
    </div>
  )
}
