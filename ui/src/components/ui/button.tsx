import { useCallback, useRef, type ComponentProps, type ReactNode } from "react"
import { cn } from "cn"

import { Words, wordsOf } from "@/components/motion/words"
import { Tip } from "./tooltip"

const VARIANTS = {
  /** The one main action of a view. */
  primary: "bg-solid text-on-solid hover:opacity-90",
  secondary: "border border-line-strong bg-surface text-fg hover:bg-hover",
  ghost: "text-fg-2 hover:bg-raised hover:text-fg",
  danger: "border border-err/50 text-err hover:bg-err/10",
}
const SIZES = { md: "h-9 px-3.5 text-base", sm: "h-7.5 px-2.5 text-sm" }

export interface ButtonProps extends ComponentProps<"button"> {
  variant?: keyof typeof VARIANTS
  size?: keyof typeof SIZES
}

export function Button({ variant = "secondary", size = "md", className, type = "button", ref, children, ...props }: ButtonProps) {
  const own = useRef<HTMLButtonElement>(null)
  const both = useCallback((el: HTMLButtonElement | null) => { own.current = el; if (typeof ref === "function") return ref(el); if (ref) ref.current = el }, [ref])
  return (
    <button
      ref={both}
      type={type}
      className={cn(
        "inline-flex shrink-0 items-center justify-center gap-1.5 rounded-md font-medium whitespace-nowrap transition-[color,background-color,border-color,opacity] select-none disabled:opacity-45 [&_svg]:size-4 [&_svg]:shrink-0",
        VARIANTS[variant], SIZES[size], className,
      )}
      {...props}
    >
      {children}
      <Words of={wordsOf(children)} box={own} />
    </button>
  )
}

/** A square button with only an icon. `label` is its accessible name and its tooltip. */
export function IconButton({ label, children, className, size = "md", variant = "ghost", ...props }: ButtonProps & { label: string; children: ReactNode }) {
  return (
    <Tip label={label}>
      <Button aria-label={label} variant={variant} size={size} className={cn(size === "sm" ? "w-7.5 px-0" : "w-9 px-0 [&_svg]:size-4.5", className)} {...props}>
        {children}
      </Button>
    </Tip>
  )
}
