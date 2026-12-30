import type { ReactNode } from "react"
import { cn } from "cn"

/**
 * A page: title, one line about it, its actions, then the content. `fill` pages (lists with a reader) use the window's
 * height and scroll inside; the others scroll as a whole.
 */
export function Page({ mark, title, note, actions, children, fill = false, className }: {
  /** A picture before the title. */ mark?: ReactNode; title: string; note?: ReactNode; actions?: ReactNode; children: ReactNode; fill?: boolean; className?: string
}) {
  return (
    <div className={cn("mx-auto flex w-full max-w-440 flex-col px-4 pt-4", fill ? "h-full min-h-0 pb-4" : "min-h-full pb-20")}>
      <header className="arrive mb-4 flex min-h-9 flex-wrap items-center gap-x-4 gap-y-2">
        <h1 className={cn("border-l border-ember pl-3 text-xl font-semibold tracking-tight", mark && "flex items-center gap-2.5")}>{mark}{title}</h1>
        {note ? <div className="min-w-0 text-base text-fg-3 max-sm:order-last max-sm:w-full max-sm:text-sm">{note}</div> : null}
        {actions ? <div className="ml-auto flex flex-wrap items-center gap-2">{actions}</div> : null}
      </header>
      <div className={cn("min-w-0", fill && "min-h-0 flex-1", className)}>{children}</div>
    </div>
  )
}
