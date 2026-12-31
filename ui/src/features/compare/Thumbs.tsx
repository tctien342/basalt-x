// Finished pages and drawings, small: in the history and under the large view. Only what this browser has drawn before; nothing is drawn for them.
import { useEffect, useRef, useState, useSyncExternalStore } from "react"
import { cn } from "cn"

import type { Width } from "@/features/chat/live-page"
import { atTry, codeOf, isOver, letter, sideAt, withFile, type Run } from "./domain"
import { keyOf, pictures, thumbs } from "./pictures"

/** The first few of one in the history, read when its line comes into view. */
export function Thumbs({ run }: { run: string }) {
  const box = useRef<HTMLDivElement>(null), [urls, setUrls] = useState<string[]>([])
  useEffect(() => {
    let gone = false, mine: string[] = []
    const eye = new IntersectionObserver(([e]) => {
      if (!e?.isIntersecting) return
      eye.disconnect()
      void thumbs(run, 6).then((files) => { if (!gone) setUrls(mine = files.map((f) => URL.createObjectURL(f))) })
    })
    eye.observe(box.current!)
    return () => { gone = true; eye.disconnect(); for (const u of mine) URL.revokeObjectURL(u) }
  }, [run])
  return <div ref={box} aria-hidden="true" className="flex gap-1">{urls.map((u) => <img key={u} src={u} alt="" draggable={false} className="mt-1.5 h-8 w-auto min-w-0 rounded-sm border border-line bg-white" />)}</div>
}

/** All first answers of a comparison in a row: which is looked at, and a click goes there. */
export function Strip({ run, width, round, place, onPlace }: { run: Run; width: Width; round: number; place: number; onPlace(place: number): void }) {
  return (
    <nav aria-label="Outputs" className="flex shrink-0 gap-1.5 overflow-x-auto border-t border-line px-3 py-2 max-sm:hidden">
      {run.order.map((_, p) => {
        const side = run.sides[sideAt(run, p, round)]
        return side ? <Small key={p} name={`Output ${letter(p)}`} code={isOver(side.state) ? codeOf(withFile(atTry(side, side.earlier.length)).text, run.kind, false) : ""} kind={run.kind} width={width} on={p === place} onClick={() => onPlace(p)} /> : null
      })}
    </nav>
  )
}
function Small({ name, code, kind, width, on, onClick }: { name: string; code: string; kind: Run["kind"]; width: Width; on: boolean; onClick(): void }) {
  const [key, setKey] = useState(""), pic = useSyncExternalStore(pictures.subscribe, () => (key ? pictures.at(key) : undefined)), file = pic?.url === undefined ? null : pic.thumb, [url, setUrl] = useState("")
  useEffect(() => { setKey(code ? keyOf(code, kind, width) : "") }, [code, kind, width])
  useEffect(() => { if (!file) return setUrl(""); const u = URL.createObjectURL(file); setUrl(u); return () => URL.revokeObjectURL(u) }, [file])
  return (
    <button type="button" aria-label={name} aria-current={on || undefined} onClick={onClick} className={cn("grid h-12 w-19 shrink-0 place-items-center overflow-hidden rounded-sm border bg-raised text-sm text-fg-3 transition-colors", on ? "border-ember" : "border-line hover:border-line-strong")}>
      {url ? <img src={url} alt="" draggable={false} className="size-full object-cover" /> : name.slice(-1)}
    </button>
  )
}
