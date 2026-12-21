// The locked screen (plan Task 8, port of serve/web/lock.js): while the server
// asks for a key and the browser has none (or a wrong one), the page is covered
// by one centred panel over the contour terrain (share.js's lockTerrain). The
// key lives in sessionStorage `basalt.key`; a refused key shows the refused
// variant; the panel hides when data flows (the stream goes live).
import { useEffect, useRef, useState } from "react"
import { IconEye, IconEyeOff, IconLock } from "@tabler/icons-react"
import { cn } from "cn"

import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { setSessionKey } from "@/lib/storage"
import { t } from "@/lib/strings"
import { useSharedState } from "@/shell/StateStream"

import { lockTerrain } from "./terrain"

export function LockScreen() {
  const { status, refused: refusedOnce, reopen } = useSharedState()
  const locked = status === "locked"
  const [refused, setRefused] = useState(false)
  const [value, setValue] = useState("")
  const [revealed, setRevealed] = useState(false)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const inputRef = useRef<HTMLInputElement>(null)
  const resizeTimer = useRef<ReturnType<typeof setTimeout> | null>(null)

  // A new lock episode (or a refused key arriving on the open panel): the
  // vanilla BTLock.show(refused) — keep the terrain, flag the input, focus it.
  useEffect(() => {
    if (!locked) return
    setRefused(refusedOnce)
    const canvas = canvasRef.current
    if (canvas) lockTerrain(canvas)
    const id = setTimeout(() => inputRef.current?.focus(), 0)
    const onResize = () => {
      if (resizeTimer.current) clearTimeout(resizeTimer.current)
      resizeTimer.current = setTimeout(() => {
        const c = canvasRef.current
        if (c) lockTerrain(c)
      }, 150)
    }
    window.addEventListener("resize", onResize)
    return () => {
      clearTimeout(id)
      window.removeEventListener("resize", onResize)
      if (resizeTimer.current) clearTimeout(resizeTimer.current)
    }
  }, [locked, refusedOnce])

  if (!locked) return null

  // The hint splits around the flag so `--api-key` renders as code (vanilla).
  const [pre, post] = t("lock.hint", { flag: "\u0001" }).split("\u0001")

  function submit(event: React.FormEvent): void {
    event.preventDefault()
    const k = value.trim()
    if (!k) return
    setSessionKey(k)
    reopen() // the stream reconnects with the key; data flowing hides the panel
  }

  return (
    <div className="glass-scrim" role="dialog" aria-modal="true" aria-label={t("ui.locked")}>
      <canvas ref={canvasRef} aria-hidden="true" className="absolute inset-0 size-full" />
      <form
        autoComplete="off"
        onSubmit={submit}
        className="glass-panel corner-bracket relative z-10 w-[min(92vw,430px)] p-5"
      >
        <div className="flex items-center gap-2 text-fg-2">
          <IconLock className="size-3.5" aria-hidden="true" />
          <span className="font-mono text-[10px] font-medium uppercase tracking-[0.08em]">{t("lock.label")}</span>
        </div>
        <h1 className="mt-2 text-[17px] font-medium text-fg">{t("lock.title")}</h1>
        <p className="mt-1.5 font-mono text-xs leading-relaxed text-fg-3">
          {pre}
          <code className="rounded border border-border-line bg-surface-2 px-1 py-0.5 text-fg-2">--api-key</code>
          {post}
        </p>
        <div className="mt-4 flex items-center gap-2">
          <div className={cn("flex flex-1 items-center gap-1 rounded-[8px] border bg-surface-2 px-2", refused ? "border-err/60" : "border-border-line")}>
            <Input
              ref={inputRef}
              value={value}
              onChange={(e) => {
                setValue(e.target.value)
                setRefused(false) // typing clears the refusal, as the vanilla input did
              }}
              type={revealed ? "text" : "password"}
              autoComplete="off"
              spellCheck={false}
              aria-label={t("lock.label")}
              placeholder={t("lock.placeholder")}
              className="h-8 border-0 bg-transparent px-1 font-mono text-xs shadow-none focus-visible:ring-0"
            />
            <button
              type="button"
              onClick={() => setRevealed((on) => !on)}
              aria-label={t(revealed ? "lock.hide" : "lock.show")}
              title={t(revealed ? "lock.hide" : "lock.show")}
              className="shrink-0 rounded p-1 text-fg-3 hover:text-fg"
            >
              {revealed ? <IconEyeOff className="size-3.5" /> : <IconEye className="size-3.5" />}
            </button>
          </div>
          <Button type="submit" size="sm">
            {t("lock.connect")}
          </Button>
        </div>
        <div role="alert" className="mt-2 min-h-4 font-mono text-[11px] text-err">
          {refused ? t("lock.refused") : ""}
        </div>
      </form>
      <footer className="absolute bottom-3 left-0 right-0 z-10 text-center font-mono text-[10px] text-fg-3">
        {typeof location !== "undefined" ? location.host : ""}
      </footer>
    </div>
  )
}