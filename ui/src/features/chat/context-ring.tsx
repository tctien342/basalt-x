// The ring beside Send: how full the context of this chat is. Under the pointer, or pressed: what fills it, what Infinity has folded, and the way of the reply.
import { useEffect, useMemo, useRef, useState } from "react"
import { Popover } from "radix-ui"
import { cn } from "cn"

import { api } from "@/api/client"
import { Comes } from "@/components/motion/comes"
import { Status } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Sheet } from "@/components/ui/overlay"
import { fixed, int, tokens } from "@/lib/format"
import { usePoll } from "@/lib/usePoll"
import { cellsName } from "@/features/models/context"
import { liveChars, partsOf, usedOf } from "./context"
import { Contents } from "./context-fold"
import { chat, useChat, useThreads } from "./threads"
import { WayBar, wayWord } from "./way-bar"

/** As large and about as thin as the icons beside it, with round ends; `share` of the way around from the top. */
const ROUND = 2 * Math.PI * 6.25
const line = (share: number) => `url("data:image/svg+xml,${encodeURIComponent(`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16"><circle cx="8" cy="8" r="6.25" fill="none" stroke="#000" stroke-width="1.75" stroke-linecap="round" stroke-dasharray="${share * ROUND} ${ROUND}" transform="rotate(-90 8 8)"/></svg>`)}")`
const WHOLE = line(1)
/** The colours of what Infinity keeps (`LANES`), once around. */
const MANY = "conic-gradient(var(--p0), var(--p1), var(--p3), var(--ember), var(--p2), var(--p4), var(--p0))"

function Ring({ share, endless }: { share: number; endless: boolean }) {
  const fill = endless ? MANY : share >= 0.95 ? "var(--err)" : share >= 0.8 ? "var(--warn)" : "var(--fg-2)"
  return (
    <span aria-hidden="true" data-endless={endless || undefined} className="relative block size-4">
      <i className={cn("absolute inset-0", endless && "opacity-35")} style={{ background: endless ? MANY : "var(--line-strong)", maskImage: WHOLE }} />
      {share > 0 ? <i className="absolute inset-0" style={{ background: fill, maskImage: line(share) }} /> : null}
    </span>
  )
}

const OPEN_MS = 120, CLOSE_MS = 220

export function ContextRing() {
  const id = useThreads((t) => t.current), messages = useChat((s) => s.messages), work = useChat((s) => s.work), busy = useChat((s) => s.busy), at = useChat((s) => s.way?.at ?? null), way = useChat((s) => !!s.way)
  const model = useChat((s) => s.models.find((m) => m.id === s.model) ?? s.models[0]), endless = !!model?.endless, room = model?.room ?? 0
  const grows = useChat((s) => Math.floor(liveChars(s.live) / 1500))           // a reply on its way moves it in steps, not with each word
  const [open, setOpen] = useState<"over" | "pinned" | null>(null), [kept, setKept] = useState(false), button = useRef<HTMLButtonElement>(null), panel = useRef<HTMLDivElement>(null), timer = useRef<ReturnType<typeof setTimeout>>(undefined)
  const counted = messages.some((m) => m.meta?.context)
  const head = usePoll(`prompt-${model?.id ?? ""}`, () => api.lora.prompt(model!.id), { intervalMs: 60_000, active: !!model && (!!open || !counted) }).data?.blocks
  const folded = usePoll(`context-${id}`, () => api.context(id), { intervalMs: 10_000, active: !!open && endless }).data
  const page = useMemo(() => Math.round(chat().head() / 3.6), [id, work]), before = page + (head ?? []).reduce((n, b) => n + b.tokens, 0)
  const used = useMemo(() => usedOf(messages, grows * 1500, before), [messages, grows, before])
  useEffect(() => () => clearTimeout(timer.current), [])
  // Only a pointer that moves away closes it: when the reply ends, the Stop button goes and the ring slides from under a pointer that stands still.
  useEffect(() => {
    if (open !== "over") return
    const away = () => { timer.current ??= setTimeout(() => { timer.current = undefined; setOpen((o) => (o === "pinned" ? o : null)) }, CLOSE_MS) }
    const moved = (e: PointerEvent) => {
      if (!button.current?.contains(e.target as Node) && !panel.current?.contains(e.target as Node)) return away()
      clearTimeout(timer.current); timer.current = undefined
    }
    window.addEventListener("pointermove", moved); document.documentElement.addEventListener("pointerleave", away)
    return () => { window.removeEventListener("pointermove", moved); document.documentElement.removeEventListener("pointerleave", away); clearTimeout(timer.current); timer.current = undefined }
  }, [open])
  if (!room) return null
  const share = Math.min(1, used / room), percent = share > 0 && share < 0.01 ? "under 1%" : `${Math.round(share * 100)}%`
  const stop = () => { clearTimeout(timer.current); timer.current = undefined }
  const over = {
    onPointerEnter: (e: React.PointerEvent) => { if (e.pointerType === "mouse" && !open) { stop(); timer.current = setTimeout(() => { timer.current = undefined; setOpen((o) => o ?? "over") }, OPEN_MS) } },
    onPointerLeave: () => { if (!open) stop() },
  }
  return (
    <>
      <Popover.Root open={!!open} onOpenChange={(o) => { if (!o) setOpen(null) }}>
        <Popover.Anchor asChild>
          <Button ref={button} type="button" size="sm" variant="ghost" aria-haspopup="dialog" aria-expanded={!!open} aria-label={`Context: ${percent} of ${cellsName(room)} used${endless ? ", Infinity" : ""}`} className="px-1.5" {...over}
            onClick={() => { stop(); setOpen((o) => (o === "pinned" ? null : "pinned")) }}><Ring share={share} endless={endless} /></Button>
        </Popover.Anchor>
        <Popover.Portal>
          <Popover.Content ref={panel} side="top" align="end" sideOffset={8} collisionPadding={8} aria-label="Context of this chat"
            // the pointer only looks: what is being typed keeps the keyboard
            onOpenAutoFocus={(e) => { if (open !== "pinned") e.preventDefault() }} onCloseAutoFocus={(e) => e.preventDefault()}
            onInteractOutside={(e) => { if (button.current?.contains(e.target as Node)) e.preventDefault() }}
            className="z-50 w-84 max-w-[calc(100vw-1rem)] origin-(--radix-popover-content-transform-origin) hud hud-solid shadow-float">
            <Comes kind="menu" />
            <div className="grid max-h-(--radix-popover-content-available-height) gap-3.5 overflow-y-auto p-4">
              <section>
                <Title name="Context" note={endless ? "Infinity" : undefined} />
                <p className="num mt-1 flex items-baseline gap-1.5"><span className="text-xl font-semibold tracking-tight">{tokens(used)}</span><span className="text-sm text-fg-3">of {cellsName(room)} tokens{endless ? " at a time" : ""}</span><span className="ml-auto text-sm text-fg-2">{percent}</span></p>
                <Breakdown total={used} room={room} page={page} blocks={head} view={endless ? folded : undefined} />
              </section>
              {endless ? (
                <section className="border-t border-line pt-3.5">
                  <Title name="Infinity" />
                  <p className="mt-1 text-sm text-pretty text-fg-2">{folded
                    ? <>The chat can go on without an end. Older work is kept as {int(folded.nodes.length)} short {folded.nodes.length === 1 ? "label" : "labels"}{folded.archived ? `, and ${int(folded.archived)} more in the archive` : ""}.</>
                    : "The chat can go on without an end. Nothing is folded yet: the model still has every message word for word."}</p>
                  {folded ? <Button size="sm" className="mt-2.5" onClick={() => { setOpen(null); setKept(true) }}>See what the model has</Button> : null}
                </section>
              ) : null}
              {way ? (
                <section className="border-t border-line pt-3.5">
                  <Title name={busy ? "This reply" : "Last reply"}>{busy ? <Status tone={!at ? "neutral" : at === "reading" ? "read" : "ember"} live={!!at} className="text-sm">{wayWord(at)}</Status> : null}</Title>
                  <div className="mt-1"><WayBar /></div>
                  <Wrote />
                </section>
              ) : null}
            </div>
          </Popover.Content>
        </Popover.Portal>
      </Popover.Root>
      {endless ? <Sheet open={kept} onOpenChange={setKept} title="What the model has of this chat" description="The chat on the page stays whole. The model gets the newest part word for word and the rest folded."><Contents /></Sheet> : null}
    </>
  )
}

const Title = ({ name, note, children }: { name: string; note?: string; children?: React.ReactNode }) => <header className="flex items-center gap-2"><h3 className="font-semibold">{name}</h3>{note ? <span className="text-sm text-fg-3">{note}</span> : null}{children ? <span className="ml-auto">{children}</span> : null}</header>

function Breakdown({ total, room, page, blocks, view }: { total: number; room: number; page: number; blocks: { name: string; tokens: number }[] | undefined; view: Parameters<typeof partsOf>[0]["view"] }) {
  const messages = useChat((s) => s.messages)
  const parts = useMemo(() => partsOf({ messages, live: chat().get().live, blocks: blocks ?? [], page, total, view }), [messages, blocks, page, total, view])
  return (
    <>
      <div aria-hidden="true" className="mt-2 flex h-1.5 gap-px overflow-hidden rounded-full bg-raised">{parts.map((p) => <i key={p.id} className="min-w-0.5" style={{ width: `${Math.min(100, (p.tokens / room) * 100)}%`, background: p.color }} />)}</div>
      <ul aria-label="What fills the context" className="mt-3 grid gap-1 text-sm">
        {parts.map((p) => <li key={p.id} className="flex items-center gap-2"><i aria-hidden="true" className="size-2 shrink-0 rounded-full" style={{ background: p.color }} /><span className="text-fg-2">{p.name}</span><span className="num ml-auto text-fg-3">{tokens(p.tokens)}</span></li>)}
        <li className="flex items-center gap-2"><i aria-hidden="true" className="size-2 shrink-0 rounded-full border border-line-strong" /><span className="text-fg-2">Free</span><span className="num ml-auto text-fg-3">{Math.round(Math.max(0, 1 - total / room) * 100)}%</span></li>
      </ul>
      <p className="mt-2 text-xs text-fg-3">Estimates, set right by the engine&apos;s own count after each reply.</p>
    </>
  )
}

/** What the last reply came to. */
function Wrote() {
  const meta = useChat((s) => (s.busy ? undefined : s.messages.findLast((m) => m.role === "assistant")?.meta))
  return meta?.tokens ? <p className="num mt-2 text-sm text-fg-3">{int(meta.tokens)} tokens written{meta.speed ? ` at ${fixed(meta.speed, 0)} tok/s` : ""}</p> : null
}
