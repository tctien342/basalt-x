import { createContext, useContext, useRef, type CSSProperties, type ReactNode } from "react"
import { cn } from "cn"

import { Outcome } from "@/components/motion"
import { useArrival, usePulse } from "@/components/motion/hooks"

/** `true` around a Panel that is shown inside another one: it then brings its content and no second frame or title. */
const Inside = createContext(false)
export const InPanel = Inside.Provider

/** The only frame in the app. Panels are never nested: divide inside one with lines and space. */
export function Panel({ title, note, actions, children, className, bodyClassName, signal, light }: {
  title?: ReactNode
  /** One short line after the title: scope or unit. */
  note?: ReactNode
  actions?: ReactNode
  children?: ReactNode
  className?: string
  bodyClassName?: string
  /** What the panel is about right now (an id, a count, a state). When it changes, the frame lights up once. */
  signal?: string | number | null
  /** The colour of that light, from the tokens: `var(--ok)`. Neutral without it. */
  light?: string
}) {
  const box = useRef<HTMLElement>(null), arrival = useArrival()
  usePulse(box, signal)
  if (useContext(Inside)) return <div className={cn("min-w-0 pt-2", className)}>{note ? <p className="mb-2 text-sm text-fg-3">{note}</p> : null}{actions}{children}</div>
  return (
    <section style={arrival} className={cn("arrive relative flex min-w-0 flex-col hud", className)}>
      <i aria-hidden="true" className="closing"><b /></i>
      {signal !== undefined ? <i ref={box} aria-hidden="true" className="panel-light" style={light ? { "--light": light } as CSSProperties : undefined} /> : null}
      {title || actions ? (
        <header className="flex min-h-12 flex-wrap items-center gap-x-3 gap-y-1 px-4 pt-2">
          <h2 className="text-base font-semibold">{title}</h2>
          {note ? <p className="text-sm text-fg-3">{note}</p> : null}
          {actions ? <div className="ml-auto flex items-center gap-1.5">{actions}</div> : null}
        </header>
      ) : null}
      <div className={cn("min-h-0 min-w-0 flex-1 p-4 pt-2", !title && !actions && "pt-4", bodyClassName)}>{children}</div>
    </section>
  )
}

/** What a list or page says when it has nothing to show, and what to do about it. */
export function Empty({ icon, title, children, action, className }: { icon?: ReactNode; title: ReactNode; children?: ReactNode; action?: ReactNode; className?: string }) {
  return (
    <div className={cn("stagger flex flex-col items-center justify-center gap-1.5 px-6 py-12 text-center", className)}>
      {icon ? <div className="mb-1 text-fg-3 [&_svg]:size-6" aria-hidden="true">{icon}</div> : null}
      <p className="font-medium">{title}</p>
      {children ? <p className="max-w-88 text-sm text-pretty text-fg-3">{children}</p> : null}
      {action ? <div className="mt-3">{action}</div> : null}
    </div>
  )
}

export function Skeleton({ className }: { className?: string }) {
  return <div aria-hidden="true" className={cn("sweep rounded-md bg-raised", className)} />
}

/** A failed load or action: what happened, and a way on. */
export function ErrorNote({ children, action }: { children: ReactNode; action?: ReactNode }) {
  return (
    <div role="alert" className="flex flex-wrap items-center gap-3 rounded-md bg-err/10 px-3 py-2 text-sm text-err">
      <Outcome ok={false} />
      <span className="min-w-0 flex-1 basis-48">{children}</span>
      {action}
    </div>
  )
}
