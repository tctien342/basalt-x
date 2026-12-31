import { createContext, use, useLayoutEffect, type ReactNode } from "react"
import { createPortal } from "react-dom"
import { cn } from "cn"

/** The head that the views of a page share (`joined.tsx`), and the places in it that the open view fills. */
export interface Head { note: HTMLElement | null; actions: HTMLElement | null; tell(told: { fill: boolean; counts?: Counts }): void }
/** How many a view holds, by its address. */
export type Counts = Readonly<Record<string, number | undefined>>
export const HeadContext = createContext<Head | null>(null)

/** For something with a title of its own beside the list of a view. */
export const OwnHead = ({ children }: { children: ReactNode }) => <HeadContext value={null}>{children}</HeadContext>

interface PageProps {
  /** A picture before the title. */ mark?: ReactNode; title: string; note?: ReactNode; actions?: ReactNode; children: ReactNode; fill?: boolean; className?: string
  /** For the views of the page, as far as this one knows them. */ counts?: Counts
}

/**
 * A page: title, one line about it, its actions, then the content. `fill` pages (lists with a reader) use the window's
 * height and scroll inside; the others scroll as a whole. As a view of a joined page it gives its line and its actions
 * to the head that all views share, and the title there is the page's.
 */
export function Page(props: PageProps) {
  const head = use(HeadContext)
  return head ? <InHead {...props} head={head} /> : <Alone {...props} />
}

function Alone({ mark, title, note, actions, children, fill = false, className }: PageProps) {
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

function InHead({ head, note, actions, children, fill = false, className, counts }: PageProps & { head: Head }) {
  const { tell } = head, known = JSON.stringify(counts ?? {})
  useLayoutEffect(() => tell({ fill, counts: JSON.parse(known) as Counts }), [tell, fill, known])
  return (
    <>
      {note && head.note ? createPortal(note, head.note) : null}
      {actions && head.actions ? createPortal(actions, head.actions) : null}
      <div className={cn("min-w-0", fill && "h-full min-h-0", className)}>{children}</div>
    </>
  )
}
