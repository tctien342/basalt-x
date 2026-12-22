import { useEffect, useRef } from "react"
import { IconCopy, IconDownload } from "@tabler/icons-react"

import { Button } from "@/components/ui/button"
import { Modal } from "@/components/ui/overlay"
import { toast } from "@/components/ui/toast"
import { cardFile, drawCard, type CardData } from "./card"

export function ShareImage({ card, onClose }: { card: CardData | null; onClose(): void }) {
  const canvas = useRef<HTMLCanvasElement | null>(null)
  // a ref callback: the dialog mounts its content after this component renders
  const draw = (el: HTMLCanvasElement | null) => {
    canvas.current = el
    if (!el || !card) return
    drawCard(el, card)
    void Promise.all([400, 600].map((w) => document.fonts?.load(`${w} 40px Geist`))).then(() => drawCard(el, card))
  }
  useEffect(() => () => { canvas.current = null }, [])

  const blob = () => new Promise<Blob | null>((done) => (canvas.current ? canvas.current.toBlob(done, "image/png") : done(null)))
  const copy = async () => {
    try {
      const png = await blob()
      if (!png || !navigator.clipboard || !window.ClipboardItem) throw new Error("no clipboard")
      await navigator.clipboard.write([new ClipboardItem({ "image/png": png })])
      toast("Image copied")
    } catch {
      toast("Copying a picture needs HTTPS or localhost here. Use Download instead.", { tone: "err" })
    }
  }
  const download = async () => {
    const png = await blob()
    if (!png || !card) return toast("The picture could not be made.", { tone: "err" })
    const a = document.createElement("a")
    a.href = URL.createObjectURL(png)
    a.download = cardFile(card)
    a.click()
    setTimeout(() => URL.revokeObjectURL(a.href), 1000)
  }

  return (
    <Modal open={!!card} onOpenChange={(o) => { if (!o) onClose() }} title="Share image" description="1200 × 630 pixels, ready to post." className="max-w-190"
      footer={<><Button onClick={() => void copy()}><IconCopy />Copy image</Button><Button variant="primary" onClick={() => void download()}><IconDownload />Download</Button></>}>
      <canvas ref={draw} width="1200" height="630" role="img" aria-label={card ? `${card.title} for ${card.model}: ${card.figures.map((f) => `${f.label} ${f.value} tokens per second`).join(", ")}` : ""} className="w-full rounded-md border border-line" />
    </Modal>
  )
}
