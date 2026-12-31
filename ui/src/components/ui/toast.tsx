import { useSyncExternalStore } from "react"
import { IconX } from "@tabler/icons-react"
import { cn } from "cn"

import { Outcome, Rows } from "@/components/motion"
import { IconButton } from "./button"

interface Toast { id: number; text: string; tone: "neutral" | "err"; action?: { label: string; run(): void } }

let items: Toast[] = [], next = 1
const subs = new Set<() => void>()
const set = (v: Toast[]) => { items = v; for (const f of subs) f() }
const drop = (id: number) => set(items.filter((t) => t.id !== id))
/** For the tests: what one of them said is not there in the next (`src/test-setup.ts`). */
export const clearToasts = () => set([])

/** Says what just happened, with an optional way back ("Undo"). Errors stay until closed. */
export function toast(text: string, options: { tone?: "neutral" | "err"; action?: Toast["action"] } = {}): void {
  const id = next++, tone = options.tone ?? "neutral"
  set([...items.slice(-2), { id, text, tone, action: options.action }])
  if (tone !== "err") setTimeout(() => drop(id), options.action ? 9000 : 4500)
}

export function Toaster() {
  const list = useSyncExternalStore((f) => (subs.add(f), () => subs.delete(f)), () => items)
  return (
    <div role="status" aria-live="polite" className="pointer-events-none fixed inset-x-4 bottom-20 z-60 md:bottom-5">
      <Rows as="div" above={-16} className="flex flex-col items-center gap-2">
      {list.map((t) => (
        <div key={t.id} className={cn("pointer-events-auto flex max-w-lg items-center gap-3 hud hud-solid py-1.5 pr-1.5 pl-4 shadow-float", t.tone === "err" ? "border-err/60" : "border-line-strong")}>
          {t.tone === "err" ? <Outcome ok={false} /> : null}
          <span className={cn("py-1", t.tone === "err" && "text-err")}>{t.text}</span>
          {t.action ? <button type="button" className="h-7.5 rounded-md px-2 font-medium underline underline-offset-3 hover:bg-raised" onClick={() => { t.action?.run(); drop(t.id) }}>{t.action.label}</button> : null}
          <IconButton label="Close message" size="sm" onClick={() => drop(t.id)}><IconX /></IconButton>
        </div>
      ))}
      </Rows>
    </div>
  )
}
