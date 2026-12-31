import { useEffect, useRef, useState } from "react"
import type { MountedAvatar } from "open-bot-avatar/dom"
import { cn } from "cn"

import { COLOURS, partsOf, type Look } from "@/lib/avatar"
import { useMediaQuery } from "@/lib/useMediaQuery"

const kit = () => import("open-bot-avatar")

const drawn = new Map<Look, string>()
let last: Promise<unknown> = Promise.resolve()
/** The look as a picture's address. One after another, each in a task of its own: the first of a shape takes some 30 ms. */
export function draw(look: Look): Promise<string> {
  const next = last.then(async () => {
    const had = drawn.get(look)
    if (had) return had
    const { getExample, renderAvatarSvg } = await kit(), [shape, colour] = partsOf(look)
    await new Promise((r) => setTimeout(r))
    const src = URL.createObjectURL(new Blob([renderAvatarSvg(getExample(shape)!, { color: COLOURS[colour], reducedMotion: true })], { type: "image/svg+xml" }))
    drawn.set(look, src)
    return src
  })
  last = next.catch(() => {})
  return next
}

function Still({ look }: { look: Look }) {
  const [src, setSrc] = useState(() => drawn.get(look))
  useEffect(() => {
    let gone = false
    draw(look).then((s) => { if (!gone) setSrc(s) }, () => { /* the package did not load: the place stays empty, the name stands beside it */ })
    return () => { gone = true }
  }, [look])
  return src ? <img src={src} alt="" draggable={false} className="size-full" /> : null
}

/** Looks at the pointer; three dots hop while `busy`. Else nothing of it moves by itself: breathing and blinking took a tenth of the main thread all the time. */
const pose = (busy: boolean) => ({ state: busy ? "thinking" : "idle", reducedMotion: !busy }) as const
function Live({ look, busy }: { look: Look; busy: boolean }) {
  const host = useRef<HTMLSpanElement>(null), avatar = useRef<MountedAvatar | null>(null), now = useRef(busy)
  useEffect(() => {
    let gone = false
    Promise.all([kit(), import("open-bot-avatar/dom")]).then(([{ getExample }, { mountAvatar }]) => {
      if (gone) return
      const [shape, colour] = partsOf(look)
      avatar.current = mountAvatar(host.current!, { definition: getExample(shape)!, color: COLOURS[colour], followPointer: true, label: "", ...pose(now.current) })
    }, () => { /* as above */ })
    return () => { gone = true; avatar.current?.destroy(); avatar.current = null }
  }, [look])
  useEffect(() => { now.current = busy; avatar.current?.update(pose(busy)) }, [busy])
  return <span ref={host} className="block size-full" />
}

/**
 * The avatar of a model name (`looksOf` in lib/avatar.ts gives its look), only a picture: the name stands beside it. Without a look its place stays free.
 * `live`: it moves, unless the reader wants less motion. One at a time on the screen, and that is the button of the chat's model list.
 */
export function Avatar({ look, size, live = false, busy = false, className }: { look: Look | undefined; size: number; live?: boolean; busy?: boolean; className?: string }) {
  const still = useMediaQuery("(prefers-reduced-motion: reduce)")
  return (
    <span aria-hidden="true" data-look={look} className={cn("block shrink-0", className)} style={{ width: size, height: size }}>
      {!look ? null : live && !still ? <Live key={look} look={look} busy={busy} /> : <Still key={look} look={look} />}
    </span>
  )
}
