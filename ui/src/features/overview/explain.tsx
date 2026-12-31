/** The button on the 3D picture that explains it: every part with its meaning, its readings now and a small moving picture. The part one points at stands out in the large one. */
import { useEffect, useRef, useState } from "react"
import { IconInfoCircle, IconX } from "@tabler/icons-react"
import { cn } from "cn"
import { Popover } from "radix-ui"

import type { Frame } from "@/app/engine"
import { PACE, paced } from "@/components/motion/clock"
import { Button, IconButton } from "@/components/ui/button"
import { useMediaQuery } from "@/lib/useMediaQuery"
import { places, sceneData, type Show } from "@/scene/feed"
import type { Part, SceneData } from "@/scene/scene"
import { spot } from "@/scene/spot"
import { Comes } from "@/components/motion/comes"
import { createArt } from "./part-art"
import { explained, type Explained } from "./parts"

export function Explain({ frame, show, live, className }: { frame: Frame; show: Show | null; live: boolean; className?: string }) {
  const [open, setOpen] = useState(false), wide = useMediaQuery("(min-width: 64rem)")
  return (
    <Popover.Root open={open} onOpenChange={setOpen}>
      <Popover.Trigger asChild><Button size="sm" className={cn("cursor-pointer data-[state=open]:border-fg-3 data-[state=open]:text-fg", className)}><IconInfoCircle />What you see</Button></Popover.Trigger>
      <Popover.Portal>
        {/* beside the picture, not over it; the picture can still be turned while this is open */}
        <Popover.Content side={wide ? "right" : "bottom"} align="end" sideOffset={wide ? 12 : 8} collisionPadding={8} aria-label="What the picture shows"
          onInteractOutside={(e) => { if ((e.detail.originalEvent.target as Element | null)?.closest?.("[data-stage]")) e.preventDefault() }}
          onOpenAutoFocus={(e) => { e.preventDefault(); (e.currentTarget as HTMLElement).focus() }}
          className="z-50 flex max-h-[min(46rem,var(--radix-popover-content-available-height))] w-[min(24rem,calc(100vw-1rem))] flex-col lg:w-77 xl:w-83 origin-(--radix-popover-content-transform-origin) hud hud-solid shadow-float outline-none max-lg:max-h-[min(30rem,80dvh)]">
          <Comes kind="menu" />
          <header className="flex items-start gap-2 border-b border-line py-2.5 pr-2 pl-4">
            <div className="min-w-0 flex-1"><h2 className="font-semibold">What you see</h2><p className="text-sm text-pretty text-fg-3">Point at a part, or tap it, and it stands out in the picture.</p></div>
            <Popover.Close asChild><IconButton label="Close" size="sm"><IconX /></IconButton></Popover.Close>
          </header>
          <Parts frame={frame} show={show} live={live} />
        </Popover.Content>
      </Popover.Portal>
    </Popover.Root>
  )
}

function Parts({ frame, show, live }: { frame: Frame; show: Show | null; live: boolean }) {
  const parts = explained(frame, show), tier = useRef<number[]>([]), [kept, keep] = useState<Part | null>(null), [over, point] = useState<Part | null>(null)
  const can = (id: Part | null) => (parts.some((p) => p.id === id && p.on) ? id : null), out = can(over) ?? can(kept)
  const now = useRef<{ data: SceneData; on: Map<Part, boolean> } | null>(null), arts = useRef(new Map<Part, { art: ReturnType<typeof createArt>; box: HTMLCanvasElement }>())
  const still = useMediaQuery("(prefers-reduced-motion: reduce)")
  useEffect(() => { spot.part = out; return () => { spot.part = null } }, [out])
  useEffect(() => {
    tier.current = places(frame.experts_map, tier.current)
    now.current = { data: sceneData(frame, show, undefined, live, tier.current), on: new Map(explained(frame, show).map((p) => [p.id, p.on])) }
    if (still) for (const [id, a] of arts.current) a.art.draw(performance.now(), now.current.data, !!now.current.on.get(id), true)
  }, [frame, show, live, still])
  useEffect(() => {
    const all = arts.current, seen = new Set<Element>()
    // only those that are scrolled into view, thirty times a second
    const look = new IntersectionObserver((list) => list.forEach((e) => (e.isIntersecting ? seen.add(e.target) : seen.delete(e.target))))
    for (const a of all.values()) look.observe(a.box)
    const end = still ? null : paced(() => PACE.work, (t) => { if (now.current) for (const [id, a] of all) if (seen.has(a.box)) a.art.draw(t, now.current.data, !!now.current.on.get(id)) })
    const themes = new MutationObserver(() => { for (const [id, a] of all) { a.art.theme(); if (still && now.current) a.art.draw(performance.now(), now.current.data, !!now.current.on.get(id), true) } })
    themes.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] })
    return () => { end?.(); look.disconnect(); themes.disconnect() }
  }, [still])
  return (
    <ul className="stagger min-h-0 flex-1 overflow-y-auto overscroll-contain" onPointerLeave={() => point(null)}>
      {parts.map((p) => (
        <li key={p.id} onPointerEnter={(e) => { if (e.pointerType === "mouse") point(p.id) }}
          className={cn("relative border-b border-line px-4 py-3 transition-colors duration-200 last:border-0", out === p.id && "bg-raised")}>
          <i aria-hidden="true" className={cn("absolute inset-y-0 left-0 w-0.5 bg-ember transition-transform duration-200", out !== p.id && "scale-y-0")} />
          <div className="flex items-center gap-3">
            <canvas aria-hidden="true" ref={(box) => { if (!box) { arts.current.delete(p.id); return } arts.current.set(p.id, { art: createArt(box, p.id), box }) }}
              className={cn("-my-1 h-18 w-24 shrink-0 transition-opacity duration-500", !p.on && "opacity-50")} />
            <div className="min-w-0 flex-1">
              {/* the whole row takes the tap */}
              <button type="button" aria-pressed={p.on ? kept === p.id : undefined} disabled={!p.on} onClick={() => keep(kept === p.id ? null : p.id)} className="rounded-sm text-left font-medium text-balance after:absolute after:inset-0 enabled:cursor-pointer">{p.name}</button>
              {p.rests ? <p className="text-sm text-pretty text-fg-3">{p.rests}{p.on ? "" : ". This is an example"}.</p> : null}
            </div>
          </div>
          <Words part={p} />
        </li>
      ))}
    </ul>
  )
}

function Words({ part: p }: { part: Explained }) {
  return (
    <>
      <p className="mt-1.5 text-sm text-pretty text-fg-2">{p.means}</p>
      {p.figures.length ? (
        <dl className="num mt-2 grid gap-1 text-sm">
          {p.figures.map((f) => (
            <div key={f.label} className="flex items-baseline justify-between gap-3">
              <dt className="flex min-w-0 items-center gap-1.5 text-fg-3">{f.color ? <i aria-hidden="true" className="size-2 shrink-0" style={{ background: f.color }} /> : null}<span className="truncate" title={f.label}>{f.label}</span></dt>
              <dd className="text-right text-fg">{f.value}</dd>
            </div>
          ))}
        </dl>
      ) : null}
    </>
  )
}
