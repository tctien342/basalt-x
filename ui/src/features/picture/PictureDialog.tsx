// The dialog of a picture to share: its shape, its background, and the way to take it along. What is in the picture is drawn by whoever opens it. Nothing is sent anywhere.
import { useEffect, useEffectEvent, useState, useSyncExternalStore, type ReactNode } from "react"
import { IconCopy, IconDownload, IconShare2 } from "@tabler/icons-react"
import { cn } from "cn"

import { Button } from "@/components/ui/button"
import { Modal } from "@/components/ui/overlay"
import { Segmented } from "@/components/ui/segmented"
import { toast } from "@/components/ui/toast"
import { GroundList } from "./GroundList"
import { own } from "./own"
import { Unpainted } from "./run"

/** `full`: all of it, from its beginning to its end. */
export type Shape = "wide" | "tall" | "full"
/** `ground` goes to `paint`. When `signal` is aborted another picture is wanted: throw. */
export interface Making { shape: Shape; ground: string; canvas: HTMLCanvasElement; signal: AbortSignal }

interface Props {
  title: string; alt: string; /** The name of the file, with its end. */ file: string; shapes: { value: Shape; label: string }[]
  /** Changes when there is something else in the picture. Shape and background are known here. */ of: string
  /** Sizes the canvas and draws all of it. */ make(o: Making): Promise<void>
  /** How far it is, while the first one is made. */ making?: string
  /** Between the shapes and the picture. */ above?: ReactNode; /** In the foot, beside Copy. */ more?: ReactNode; onClose(): void
}
export function PictureDialog({ title, alt, file: name, shapes, of, make, making, above, more, onClose }: Props) {
  const [ground, setGround] = useState(() => (document.documentElement.dataset.theme === "light" ? "stone" : "ember")), [shape, setShape] = useState<Shape>("wide")
  const [shown, setShown] = useState<{ url: string; png: Blob; w: number; h: number; of: string; shape: Shape } | null>(null), [fault, setFault] = useState("")

  // an own one is another picture with each version
  const version = useSyncExternalStore(own.subscribe, () => own.get().rows?.find((r) => `own.${r.id}` === ground)?.version ?? 0)
  const key = `${shape} ${ground} ${version} ${of}`, draws = useEffectEvent(make)
  useEffect(() => {
    const stop = new AbortController(), { signal } = stop
    const run = async () => {
      const canvas = document.createElement("canvas")
      await null          // the effects of the one who opened it come after these
      signal.throwIfAborted()
      await draws({ shape, ground, canvas, signal })
      const png = await new Promise<Blob | null>((r) => canvas.toBlob(r, "image/png"))
      if (signal.aborted) return
      if (!png) throw new Error("too large")
      setShown({ url: URL.createObjectURL(png), png, w: canvas.width, h: canvas.height, of: key, shape })
    }
    setFault("")
    void run().catch((e) => { if (!signal.aborted) setFault(e instanceof Unpainted ? `This background could not be drawn: ${e.message}` : "This browser could not make the picture. Try another shape.") })
    return () => stop.abort(new Error("closed"))
  }, [shape, ground, key])
  useEffect(() => () => { if (shown) URL.revokeObjectURL(shown.url) }, [shown])

  // the picture before it stays while the next one is made, but cannot be taken for it
  const ready = !!shown && shown.of === key && !fault, png = ready ? shown.png : undefined, url = ready ? shown.url : undefined
  const file = png ? new File([png], name, { type: "image/png" }) : null, sends = !!file && !!navigator.canShare?.({ files: [file] })
  const copy = async () => {
    if (!png) return
    try { await navigator.clipboard.write([new ClipboardItem({ "image/png": png })]); toast("Picture copied") }
    catch { toast("Copying a picture needs HTTPS or localhost here. Use Download instead.", { tone: "err" }) }
  }
  const download = () => { if (!url) return; const a = document.createElement("a"); a.href = url; a.download = name; a.click() }
  return (
    <Modal open onOpenChange={(o) => { if (!o) onClose() }} title={title} description="One picture, made in this browser. It is sent nowhere until you do it." size="full" tall
      footer={<><span className="num mr-auto text-sm text-fg-3 max-sm:hidden">{shown && ready ? `${shown.w} × ${shown.h} px` : ""}</span>{sends ? <Button onClick={() => { void (file && navigator.share({ files: [file] }))?.catch(() => { /* closed again */ }) }}><IconShare2 />Share</Button> : null}{more}<Button disabled={!ready} onClick={() => void copy()}><IconCopy />Copy</Button><Button variant="primary" disabled={!ready} onClick={download}><IconDownload />Download</Button></>}>
      <div className="flex h-full min-h-0 flex-col gap-3">
        <div className="flex flex-wrap gap-2"><Segmented<Shape> label="Shape" value={shape} onChange={setShape} options={shapes} /></div>
        {above}
        <div className="flex min-h-0 flex-1 flex-col gap-3 lg:flex-row lg:gap-4">
          <GroundList value={ground} onChange={setGround} />
          <div data-still className={cn("grid min-h-0 min-w-0 flex-1 place-items-center overflow-auto bg-bg", shown?.shape !== "full" && "grid-rows-1")}>
            {fault ? <p role="alert" className="p-6 text-center text-fg-2">{fault}</p> : shown ? <img src={shown.url} alt={alt} aria-busy={!ready} className={cn("transition-opacity duration-200", !ready && "opacity-40", shown.shape === "full" ? "w-full max-w-4xl" : "max-h-full max-w-full object-contain")} />
              : <p role="status" className="p-6 text-fg-3">The picture is being made{making ? <span className="num">, {making}</span> : null}</p>}
          </div>
        </div>
      </div>
    </Modal>
  )
}
