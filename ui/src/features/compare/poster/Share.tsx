// "Share your comparison": the run as one picture, made here in the browser. Nothing is sent anywhere.
import { useEffect, useMemo, useRef, useState } from "react"
import { createPortal } from "react-dom"
import { cn } from "cn"

import { draw as avatarOf } from "@/components/avatar"
import { languages } from "@/features/chat/highlight"
import { WINDOWS, type Width } from "@/features/chat/live-page"
import { Markdown } from "@/features/chat/markdown"
import { still, stillImage } from "@/features/chat/still"
import { sans } from "@/features/picture/letters"
import { paint } from "@/features/picture/paint"
import { PictureDialog, type Making, type Shape } from "@/features/picture/PictureDialog"
import { COLOURS, hash, partsOf } from "@/lib/avatar"
import type { Who } from "../Column"
import { codeOf, scaleOf, sideAt, withFile, type Run, type Side } from "../domain"
import { picture as pictureOf } from "../pictures"
import { draw, INSET, plan, specOf, type Out, type Plate, type Poster, type Shown } from "./poster"
import { saidOf } from "./said"

/** The letters of a text answer, times the page's own; on a picture for the phone larger. */
const LETTERS: Record<Shape, number> = { wide: 1.3, tall: 1.75, full: 1.3 }
/** What a browser still draws: one side of a canvas, and all of it (Safari on a phone draws less and gets a coarser picture). The ground of a long one is drawn smaller and laid larger. */
const SIDE = 16000, AREA = 9e7, GROUND = 1.6e7

/** What of the picture stays the same whatever its ground: the pages and drawings, as the cards have them (../pictures.ts); pages down to their end, so that a high card has more to show. */
type Got = { shown: Shown | null; why: string; text?: boolean }
async function picture(run: Run, side: Side, width: Width, signal: AbortSignal): Promise<Got> {
  if (run.kind === "text") return { shown: null, why: side.why ?? "It gave no answer.", text: !!side.text.trim() }
  const code = codeOf(side.text, run.kind, false)
  if (!code) return side.text.trim() ? { shown: null, why: "", text: true } : { shown: null, why: side.why ?? "It gave no answer." }
  const p = await pictureOf(code, run.kind, width, signal, run.kind === "html")
  if (p.url === undefined) return { shown: null, why: p.fault }
  const url = URL.createObjectURL(p.fine)
  try { return { shown: { image: await loaded(url), w: p.w, h: p.h }, why: "" } } catch { return { shown: null, why: "This browser cannot draw it into a picture." } } finally { URL.revokeObjectURL(url) }
}
const loaded = async (src: string) => { const i = new Image(); i.src = src; await i.decode(); return i }

export function Share({ run: given, whos, width, onClose }: { run: Run; whos: Who[]; width: Width; onClose(): void }) {
  const run = useMemo(() => ({ ...given, sides: given.sides.map(withFile) }), [given])
  const texts = useRef<HTMLDivElement>(null), got = useRef<Promise<Got>[] | null>(null)
  const times = run.times, n = run.order.length, [drawn, setDrawn] = useState(0), [out, setOut] = useState<ReadonlySet<number>>(new Set())

  useEffect(() => {
    const stop = new AbortController()
    setDrawn(0)
    got.current = run.sides.map((s) => picture(run, s, width, stop.signal).finally(() => { if (!stop.signal.aborted) setDrawn((n) => n + 1) }))
    for (const p of got.current) p.catch(() => { /* closed before anybody asked for it */ })
    return () => { stop.abort(new Error("closed")); got.current = null }
  }, [run, width])

  const make = async ({ shape, ground, canvas, signal }: Making) => {
    const all = await Promise.all(got.current ?? [])
    await Promise.all([...[400, 500, 600].map((w) => document.fonts.load(`${w} 40px Geist`)), languages()])
    await new Promise((r) => setTimeout(r, 60))          // the texts have their colours
    signal.throwIfAborted()
    let theme = document.documentElement.dataset.theme
    const wants = run.order.map((_, i) => Array.from({ length: times }, (_, r) => sideAt(run, i, r)).filter((at) => !out.has(at))), letters = LETTERS[shape], edge = INSET / letters
    const set = (at: number, w: number) => { const el = texts.current!.children[at] as HTMLElement; el.dataset.theme = theme; el.style.fontFamily = sans(run.sides[at].text); el.style.padding = `${edge}px`; el.style.width = `${w / letters}px`; return el }
    const high = async (at: number, w: number) => { const g = all[at]; return g.text ? set(at, w).offsetHeight * letters : g.shown ? (g.shown.h / g.shown.w) * w : 0 }
    const x = canvas.getContext("2d")!, ratio = run.kind === "svg" ? Math.max(...await Promise.all(wants.flat().map((at) => high(at, 1)))) || 1 : run.kind === "text" ? 0.9 : WINDOWS[width].h / WINDOWS[width].w
    const said = saidOf(run, whos, wants), scale = run.hidden || !run.sides.some((s) => s.figures.tokens) ? 0 : scaleOf(run), seed = hash(run.prompt)
    const plates = await Promise.all(said.cards.map(async (card, i): Promise<Plate> => {
      const who = whos[i]
      return { ...card, name: who.hidden ? `Alias ${who.name}` : who.name, colour: who.look ? COLOURS[partsOf(who.look)[1]] : "", avatar: who.look ? await avatarOf(who.look).then(loaded).catch(() => undefined) : undefined,
        outs: card.outs.map((told, k): Out => {
          const at = wants[i][k], g = all[at], of = g.shown
          return { ...told, shown: of, why: who.hidden && g.why === run.sides[at].why ? "It was not finished." : g.why, size: run.kind === "html" && of ? `${of.w} px` : run.kind === "svg" ? /viewBox\s*=\s*["']\s*\S+?[\s,]+\S+?[\s,]+([\d.]+)[\s,]+([\d.]+)/i.exec(run.sides[at].text)?.slice(1).join(" × ") ?? "" : "" }
        }) }
    }))
    const about = `${{ text: "Text", html: "HTML", svg: "SVG" }[run.kind]}, ${n} aliases${times > 1 ? `, ${times} answers each` : ""}`
    // a name that somebody gave it; without one the server has the beginning of the prompt there
    const plain = (t: string) => t.replace(/[\s…]+/g, " ").trim(), title = plain(run.prompt).startsWith(plain(run.title)) ? "" : run.title
    const d: Poster = { seed, title, about, prompt: run.prompt, kind: run.kind, same: said.same, measured: said.measured, model: (run.model ?? "").split("/").at(-1)!, at: run.at * 1000, plates, scale }
    const p = await plan(x, d, shape, ratio, (i, k, w) => high(wants[i][k], w))
    const size = Math.min(2, SIDE / p.h, Math.sqrt(AREA / (p.w * p.h))), spec = specOf(p, seed, plates.map((q) => q.colour), Math.min(size, Math.sqrt(GROUND / (p.w * p.h))))
    const { picture, style } = await paint(ground, spec, signal)
    theme = style.theme
    // the texts, in the letters and colours that they have there
    for (const [i, q] of plates.entries()) for (const [k, o] of q.outs.entries()) if (all[wants[i][k]].text) {
      const el = set(wants[i][k], p.places[i].outs[k].w), s = still(el), row = parseFloat(getComputedStyle(el).lineHeight) || 22
      o.shown = { image: await stillImage(s, true), w: s.w, h: s.h, lines: Math.round(s.h / row) }
    }
    signal.throwIfAborted()
    draw(canvas, d, p, picture, style, size); picture.close()
  }

  const file = `basalt-comparison-${run.prompt.normalize("NFD").replace(/[\u0300-\u036f]/g, "").replace(/đ/gi, "d").toLowerCase().replace(/[^a-z0-9]+/g, "-").slice(0, 40).replace(/^-|-$/g, "") || "picture"}.png`
  return (
    <>
      <PictureDialog title="Share your comparison" alt={`The comparison as a picture: ${run.prompt}`} file={file} of={`${whos.map((w) => `${w.name}/${w.look}`).join(" ")} ${[...out].join(" ")}`} make={make} onClose={onClose}
        shapes={[{ value: "wide", label: "Wide" }, { value: "tall", label: "Tall" }, { value: "full", label: run.kind === "text" ? "Whole text" : run.kind === "html" ? "Whole page" : "As tall as it needs" }]}
        making={run.kind === "text" ? undefined : `${Math.min(drawn, run.sides.length)} of ${run.sides.length} answers drawn`} above={times > 1 ? (
          <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5 text-sm">
            <span className="text-fg-3">Answers in it</span>
            {whos.map((w, i) => (
              <span key={i} role="group" aria-label={w.hidden ? `Alias ${w.name}` : w.name} className="flex items-center gap-1">
                <span className="mr-1 text-fg-2">{w.hidden ? `Alias ${w.name}` : w.name}</span>
                {Array.from({ length: times }, (_, r) => {
                  const at = sideAt(run, i, r), on = !out.has(at), last = on && Array.from({ length: times }, (_, k) => sideAt(run, i, k)).filter((k) => !out.has(k)).length === 1
                  return <button key={r} type="button" aria-pressed={on} disabled={last} title={last ? "One answer of each alias stays" : on ? "Leave it out" : "Take it in"} onClick={() => { const next = new Set(out); if (on) next.add(at); else next.delete(at); setOut(next) }}
                    className={cn("num grid size-7 place-items-center rounded-md border", on ? "border-line-strong bg-raised font-semibold" : "border-line text-fg-3 line-through")}>{r + 1}</button>
                })}
              </span>
            ))}
          </div>
        ) : null} />
      {/* The texts as they stand in the picture; seen by nobody here. Not in the dialog: it grows while it opens, and what is measured in it is too small then. */}
      {createPortal(
        <div ref={texts} aria-hidden="true" inert className="pointer-events-none fixed top-0 right-full">
          {run.sides.map((s, at) => <div key={at} className="bg-transparent text-fg [&_button]:hidden! [&_div]:overflow-visible! [&_pre]:overflow-visible! [&_pre]:whitespace-pre-wrap! [&_code]:whitespace-pre-wrap!"><Markdown text={s.text} mend={false} /></div>)}
        </div>, document.body)}
    </>
  )
}
