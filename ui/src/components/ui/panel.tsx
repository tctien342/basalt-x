import type { ReactNode } from "react"
import { cn } from "cn"

/** The only frame in the app. Panels are never nested: divide inside one with lines and space. */
export function Panel({ title, note, actions, children, className, bodyClassName }: {
  title?: ReactNode
  /** One short line after the title: scope or unit. */
  note?: ReactNode
  actions?: ReactNode
  children?: ReactNode
  className?: string
  bodyClassName?: string
}) {
  return (
    <section className={cn("flex min-w-0 flex-col rounded-lg border border-line bg-surface", className)}>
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
    <div className={cn("flex flex-col items-center justify-center gap-1.5 px-6 py-12 text-center", className)}>
      {icon ? <div className="mb-1 text-fg-3 [&_svg]:size-6" aria-hidden="true">{icon}</div> : null}
      <p className="font-medium">{title}</p>
      {children ? <p className="max-w-88 text-sm text-pretty text-fg-3">{children}</p> : null}
      {action ? <div className="mt-3">{action}</div> : null}
    </div>
  )
}

export function Skeleton({ className }: { className?: string }) {
  return <div aria-hidden="true" className={cn("animate-pulse rounded-md bg-raised", className)} />
}

/** A failed load or action: what happened, and a way on. */
export function ErrorNote({ children, action }: { children: ReactNode; action?: ReactNode }) {
  return (
    <div role="alert" className="flex flex-wrap items-center gap-3 rounded-md bg-err/10 px-3 py-2 text-sm text-err">
      <span className="min-w-0 flex-1">{children}</span>
      {action}
    </div>
  )
}
