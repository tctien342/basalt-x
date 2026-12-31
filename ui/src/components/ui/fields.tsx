import { useId, type ComponentProps, type ReactNode } from "react"
import { IconSearch } from "@tabler/icons-react"
import { cn } from "cn"
import { Switch as RSwitch } from "radix-ui"

/** The look of what is typed or picked in. */
export const box = "w-full rounded-md border border-line-strong bg-surface text-base text-fg placeholder:text-fg-3 transition-colors hover:border-fg-3 focus-visible:border-ember focus-visible:outline-1 focus-visible:outline-offset-0 aria-invalid:border-err disabled:opacity-50"

export function Input({ className, ...props }: ComponentProps<"input">) {
  return <input className={cn(box, "h-9 px-3", className)} {...props} />
}
export function Textarea({ className, ...props }: ComponentProps<"textarea">) {
  return <textarea className={cn(box, "min-h-20 px-3 py-2 leading-relaxed", className)} {...props} />
}
/** `count`: how many are left, at the end of the field, so that nothing beside it moves. */
export function SearchInput({ className, label, count, ...props }: ComponentProps<"input"> & { label: string; count?: string }) {
  return (
    <span className={cn("relative block", className)}>
      <IconSearch aria-hidden="true" className="pointer-events-none absolute top-2.5 left-2.5 size-4 text-fg-3" />
      <input type="search" aria-label={label} placeholder={label} className={cn(box, "h-9 pl-8.5 [&::-webkit-search-cancel-button]:hidden", count ? "pr-24" : "pr-3")} {...props} />
      {count === undefined ? null : <span role="status" className="num pointer-events-none absolute inset-y-0 right-3 flex items-center text-sm text-fg-3">{count}</span>}
    </span>
  )
}
export function Switch({ label, className, ...props }: ComponentProps<typeof RSwitch.Root> & { label: string }) {
  return (
    <RSwitch.Root aria-label={label} className={cn("relative h-5 w-9 shrink-0 rounded-full bg-line-strong transition-colors data-[state=checked]:bg-solid disabled:opacity-45", className)} {...props}>
      <RSwitch.Thumb className="block size-4 translate-x-0.5 rounded-full bg-surface transition-transform data-[state=checked]:translate-x-4.5" />
    </RSwitch.Root>
  )
}
/** Label above, hint or error below, wired for screen readers. The child gets id and aria props. */
export function Field({ label, hint, error, children, className }: {
  label: ReactNode; hint?: ReactNode; error?: ReactNode; className?: string
  children: (control: { id: string; "aria-describedby"?: string; "aria-invalid"?: boolean }) => ReactNode
}) {
  const id = useId(), note = error || hint
  return (
    <div className={cn("flex min-w-0 flex-col gap-1.5", className)}>
      <label htmlFor={id} className="text-sm font-medium text-fg-2">{label}</label>
      {children({ id, "aria-describedby": note ? `${id}-n` : undefined, "aria-invalid": error ? true : undefined })}
      {note ? <p id={`${id}-n`} className={cn("text-sm transition-colors", error ? "text-err" : "text-fg-3")}>{note}</p> : null}
    </div>
  )
}
