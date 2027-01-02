// The panels beside the conversation that are about this chat: its list of steps (the calls of its tools: timeline.tsx, its sandbox: sandbox.tsx). It is there only when it has something to show.
import { useMemo, useState, type ReactNode } from "react"
import { IconCheck, IconChevronRight, IconCircle, IconCircleDot, IconMinus } from "@tabler/icons-react"
import { cn } from "cn"

import { Panel } from "@/components/ui/panel"
import { useChat } from "./threads"
import { openOf, progress, todosOf, type Todo } from "./todo"

export const STEP: Record<Todo["state"], { icon: ReactNode; said: string; text: string }> = {
  pending: { icon: <IconCircle className="text-fg-3" />, said: "Open", text: "text-fg-2" },
  in_progress: { icon: <IconCircleDot className="text-ember" />, said: "Now", text: "font-medium text-fg" },
  done: { icon: <IconCheck className="text-ok" />, said: "Done", text: "text-fg-3" },
  dropped: { icon: <IconMinus className="text-fg-3" />, said: "Dropped", text: "text-fg-3 line-through" },
}

/** What the model set out to do (todo.ts). It folds when nothing of it is open. */
export function Todos() {
  const messages = useChat((s) => s.messages), list = useMemo(() => todosOf(messages), [messages]), over = !openOf(list).length
  const [choice, setChoice] = useState<{ over: boolean; open: boolean } | null>(null), open = choice?.over === over ? choice.open : !over
  if (!list) return null
  return (
    <Panel title="To do" className="shrink-0 animate-none!" bodyClassName={open ? undefined : "p-0 pb-2"} actions={
      <button type="button" aria-expanded={open} onClick={() => setChoice({ over, open: !open })} className="flex min-h-7.5 items-center gap-1.5 rounded-sm text-sm text-fg-3 transition-colors hover:text-fg">
        <span role="status" className="num">{progress(list)}</span><IconChevronRight aria-hidden="true" className={cn("size-4 transition-transform", open && "rotate-90")} />
      </button>}>
      {open ? (
        <ol aria-label="Steps" tabIndex={0} className="grid max-h-72 gap-1.5 overflow-y-auto text-sm">
          {list.map((t, i) => (
            <li key={i} aria-current={t.state === "in_progress" ? "step" : undefined} className="flex items-start gap-2 [&>svg]:mt-0.5 [&>svg]:size-4 [&>svg]:shrink-0">
              {STEP[t.state].icon}<span className="sr-only">{STEP[t.state].said}: </span><span className={cn("min-w-0 text-pretty [overflow-wrap:anywhere]", STEP[t.state].text)}>{t.text}</span>
            </li>
          ))}
        </ol>
      ) : null}
    </Panel>
  )
}
