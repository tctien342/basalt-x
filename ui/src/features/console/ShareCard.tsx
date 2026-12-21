// The Share card (plan Task 8, port of serve/web/share.js): the 1200x630 card
// — "Best this session" or "Bench", plus Salty's trading-card look behind
// "Switch style" — in a dialog over a dimmed, blurred page. The close, Copy
// image and Download controls are DOM over the canvas, so the exported PNG is
// clean. The card is always English: it is an image to post, and the canvas
// fonts are Geist's Latin subset.
import { useEffect, useRef, useState } from "react"
import { IconArrowsRightLeft, IconCheck, IconCopy, IconDownload, IconX } from "@tabler/icons-react"
import { cn } from "cn"

import { Button } from "@/components/ui/button"
import { t, type StringKey } from "@/lib/strings"

import { cardDate, cardFileName, drawCard, POSES, type CardFigure, type ShareCardData } from "./card"

const FONTS = [
  "800 20px Geist",
  "700 20px Geist",
  "600 20px Geist",
  "500 20px Geist",
  '700 20px "Geist Mono"',
  '500 20px "Geist Mono"',
  '400 20px "Geist Mono"',
]

const assetBase = (): string =>
  (import.meta as { env?: { BASE_URL?: string } }).env?.BASE_URL ?? "/web/"

// The mark without its tile, cropped to the columns (vanilla markImage).
async function markImage(): Promise<HTMLImageElement | null> {
  try {
    const svg = (
      await (await fetch(assetBase() + "mark.svg", { cache: "no-store" })).text()
    )
      .replace(/<rect[^>]*rx="14"[^>]*\/>/, "")
      .replace('viewBox="0 0 64 64" width="64" height="64"', 'viewBox="9.4 10.4 45.2 43.2" width="452" height="432"')
    const img = new Image()
    img.src = "data:image/svg+xml;base64," + btoa(svg)
    await img.decode()
    return img
  } catch {
    return null
  }
}

const saltyImgs = new Map<string, HTMLImageElement | null>()
async function saltyImage(pose: string): Promise<HTMLImageElement | null> {
  if (saltyImgs.has(pose)) return saltyImgs.get(pose) ?? null
  try {
    const img = new Image()
    img.src = `${assetBase()}salty-card-${pose}.webp`
    await img.decode()
    saltyImgs.set(pose, img)
    return img
  } catch {
    saltyImgs.set(pose, null)
    return null
  }
}

export function ShareCard({
  data,
  onClose,
  onAgain,
}: {
  data: ShareCardData
  onClose(): void
  /** Bench cards only: "Run again" reopens a fresh pass (vanilla `again`). */
  onAgain?(): void
}) {
  const [pose, setPose] = useState<string | null>(null)
  const [copied, setCopied] = useState(false)
  const [note, setNote] = useState<StringKey | "">("")
  const [downloadHref, setDownloadHref] = useState<string | null>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const blobRef = useRef<Blob | null>(null)
  const dialogRef = useRef<HTMLDivElement>(null)
  const returnTo = useRef<Element | null>(null)
  const copyTimer = useRef<ReturnType<typeof setTimeout> | null>(null)
  const lastPose = useRef("")

  useEffect(() => {
    returnTo.current = document.activeElement
    const id = setTimeout(() => dialogRef.current?.focus(), 0)
    return () => {
      clearTimeout(id)
      if (copyTimer.current) clearTimeout(copyTimer.current)
      if (returnTo.current && document.contains(returnTo.current)) (returnTo.current as HTMLElement).focus()
    }
  }, [])

  // Draw on open and on every style flip; the async font/mark/salty loads race
  // a close through the `mine` flag (vanilla's host !== mine guard).
  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    let mine = true
    const card: CardFigure = {
      bench: data.kind === "bench" ? data.bench : undefined,
      dec: data.kind === "best" ? data.dec : undefined,
      pre: data.kind === "best" ? data.pre : undefined,
      model: data.model,
      gpu: data.gpu,
      cpu: data.cpu,
      build: data.build,
      date: cardDate((data.kind === "bench" ? data.bench.at : undefined) ?? Date.now()),
      pose,
    }
    const paint = async () => {
      try {
        const fonts = (document as Document & { fonts?: { load(f: string): Promise<unknown> } }).fonts
        if (fonts?.load) await Promise.all(FONTS.map((f) => fonts.load(f).catch(() => null)))
        const [markImg, saltyImg] = await Promise.all([
          markImage(),
          pose ? saltyImage(pose) : Promise.resolve(null),
        ])
        if (!mine) return
        card.markImg = markImg
        card.saltyImg = saltyImg
        drawCard(canvas, card)
        blobRef.current = null
        if (typeof canvas.toBlob === "function") {
          canvas.toBlob((b) => {
            if (!mine || !b) return
            blobRef.current = b
            setDownloadHref((prev) => {
              if (prev) URL.revokeObjectURL(prev)
              return URL.createObjectURL(b)
            })
          }, "image/png")
        }
      } catch {
        // A thinner canvas backend (happy-dom) may lack a drawing primitive;
        // the card keeps its DOM controls and the download simply stays clean.
      }
    }
    void paint()
    return () => {
      mine = false
    }
  }, [data, pose])

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        event.stopPropagation()
        onClose()
      }
    }
    document.addEventListener("keydown", onKey, true)
    return () => document.removeEventListener("keydown", onKey, true)
  }, [onClose])

  async function copyImage(): Promise<void> {
    try {
      const clip = navigator.clipboard as Clipboard & { write?(items: ClipboardItemsLike): Promise<void> }
      if (!clip?.write || typeof ClipboardItem === "undefined" || !blobRef.current) throw new Error("no clipboard")
      await clip.write({ "image/png": blobRef.current } as ClipboardItemsLike)
      setNote("")
      setCopied(true)
      if (copyTimer.current) clearTimeout(copyTimer.current)
      copyTimer.current = setTimeout(() => setCopied(false), 1500)
    } catch {
      setNote("topbar.clipboardOff")
    }
  }

  function switchStyle(): void {
    if (pose) {
      setPose(null)
      return
    }
    const keys = Object.keys(POSES).filter((k) => k !== lastPose.current)
    const k = keys[Math.floor(Math.random() * keys.length)]
    lastPose.current = k
    setPose(k)
  }

  const fileName = cardFileName(data.model, pose)
  return (
    <div
      className="glass-scrim"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) onClose()
      }}
    >
      <div className="flex w-[min(94vw,1200px)] flex-col items-center gap-2">
        <div
          ref={dialogRef}
          role="dialog"
          aria-modal="true"
          aria-label={data.kind === "bench" ? t("topbar.bench") : t("topbar.bestSession")}
          tabIndex={-1}
          className="glass-panel corner-bracket w-full p-2.5 outline-none"
        >
          <div className="relative">
            <canvas
              ref={canvasRef}
              width={1200}
              height={630}
              className="block w-full rounded-[7px]"
              aria-label={data.kind === "bench" ? t("bench.title") : t("topbar.bestSession")}
              role="img"
            />
            <button
              type="button"
              onClick={onClose}
              aria-label={t("topbar.close")}
              title={t("topbar.close")}
              className="absolute right-1.5 top-1.5 rounded-[6px] border border-border-line bg-surface/80 p-1 text-fg-2 backdrop-blur hover:text-fg"
            >
              <IconX className="size-3.5" />
            </button>
          </div>
          {/* DOM controls over the canvas: the exported PNG stays clean. */}
          <div className="mt-2 flex flex-wrap items-center justify-end gap-1.5">
            <p role="status" className={cn("mr-auto min-w-0 font-mono text-[10px] text-fg-3", !note && "invisible")}>
              {note ? t(note) : "·"}
            </p>
            {onAgain ? (
              <Button variant="outline" size="sm" onClick={onAgain}>
                {t("bench.again")}
              </Button>
            ) : null}
            <Button variant="outline" size="sm" onClick={switchStyle}>
              <IconArrowsRightLeft data-icon="inline-start" />
              {t("topbar.switchStyle")}
            </Button>
            <Button variant="outline" size="sm" onClick={() => void copyImage()}>
              {copied ? <IconCheck data-icon="inline-start" /> : <IconCopy data-icon="inline-start" />}
              {t(copied ? "topbar.copied" : "topbar.copyImage")}
            </Button>
            <a
              aria-label={t("topbar.download")}
              download={fileName}
              href={downloadHref ?? "#"}
              onClick={(e) => {
                if (!downloadHref) e.preventDefault()
              }}
              className="inline-flex h-8 items-center gap-1.5 rounded-[8px] bg-primary px-3 font-medium text-[11px] text-primary-foreground transition-colors hover:bg-primary/90"
            >
              <IconDownload className="size-3.5" />
              {t("topbar.download")}
            </a>
          </div>
        </div>
      </div>
    </div>
  )
}

/** The ClipboardItem map type, where the DOM lib lags the runtime. */
type ClipboardItemsLike = Record<string, Blob>