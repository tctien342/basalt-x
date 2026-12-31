// "Share your comparison": the run as one picture, made here in the browser. Nothing is sent anywhere.
import { useEffect, useMemo, useRef, useState, useSyncExternalStore } from "react"
import { createPortal } from "react-dom"
import { cn } from "cn"
import { IconCopy, IconDownload, IconShare2 } from "@tabler/icons-react"

import { draw as avatarOf } from "@/components/avatar"
import { Button } from "@/components/ui/button"
import { Modal } from "@/components/ui/overlay"
import { Segmented } from "@/components/ui/segmented"
import { toast } from "@/components/ui/toast"
import { languages } from "@/features/chat/highlight"
import type { Width } from "@/features/chat/live-page"
import { Markdown } from "@/features/chat/markdown"
import { still, stillImage } from "@/features/chat/still"
import { COLOURS, hash, partsOf } from "@/lib/avatar"
import { int } from "@/lib/format"
import type { Who } from "../Column"
import { codeOf, measuredOn, rateSaid, scaleOf, sideAt, spread, verdictOf, withFile, type Run, type Side } from "../domain"
import { picture as pictureOf } from "../pictures"
import { GroundList } from "./GroundList"
import { GROUNDS } from "./grounds"
import { own } from "./own"
import { draw, INSET, plan, sans, specOf, styleOf, type Out, type Plate, type Poster, type Shape, type Shown } from "./poster"
import { paintCode, paintOwn, Unpainted } from "./run"

/** A text is set as wide as it stands in the picture, times this: larger than the page's own letters. */
const LETTERS = 1.22, EDGE = INSET / LETTERS
/** What a browser still draws: one side of a canvas, and all of it (Safari on a phone draws less and gets a coarser picture). The ground of a long one is drawn smaller and laid larger. */
const SIDE = 16000, AREA = 9e7, GROUND = 1.6e7

/** What of the picture stays the same whatever its ground: the pages and drawings, as the cards have them (../pictures.ts); down to their end where the shape has room for it. */
type Got = { shown: Shown | null; why: string; text?: boolean }
async function picture(run: Run, side: Side, width: Width, whole: boolean, signal: AbortSignal): Promise<Got> {
  if (run.kind === "text") return { shown: null, why: side.why ?? "It gave no answer.", text: !!side.text.trim() }
  const code = codeOf(side.text, run.kind, false)
  if (!code) return side.text.trim() ? { shown: null, why: "", text: true } : { shown: null, why: side.why ?? "It gave no answer." }
  const p = await pictureOf(code, run.kind, width, signal, whole)
  if (p.url === undefined) return { shown: null, why: p.fault }
  const url = URL.createObjectURL(p.fine)
  try { return { shown: { image: await loaded(url), w: p.w, h: p.h }, why: "" } } catch { return { shown: null, why: "This browser cannot draw it into a picture." } } finally { URL.revokeObjectURL(url) }
}
const loaded = async (src: string) => { const i = new Image(); i.src = src; await i.decode(); return i }

const tokensOf = ({ figures: f, cut }: Side): Out["tokens"] => (f.tokens === undefined ? null : { all: f.tokens, thought: f.thought ?? 0, answer: f.answer ?? f.tokens - (f.thought ?? 0), more: f.more ?? 0, cut: !!cut })

export function Share({ run: given, whos, width, onClose }: { run: Run; whos: Who[]; width: Width; onClose(): void }) {
  const run = useMemo(() => ({ ...given, sides: given.sides.map(withFile) }), [given])
  const [ground, setGround] = useState(() => (document.documentElement.dataset.theme === "light" ? "stone" : "ember")), [shape, setShape] = useState<Shape>("wide")
  const [shown, setShown] = useState<{ url: string; png: Blob; w: number; h: number; of: string } | null>(null), [fault, setFault] = useState(""), texts = useRef<HTMLDivElement>(null), got = useRef<Promise<Got>[] | null>(null)
  const times = run.times, n = run.order.length, [drawn, setDrawn] = useState(0), [out, setOut] = useState<ReadonlySet<number>>(new Set())
  const wide = run.kind === "html" && width === "desktop", whole = run.kind === "html" && shape === "full"

  useEffect(() => {
    const stop = new AbortController()
    setDrawn(0)
    got.current = run.sides.map((s) => picture(run, s, width, whole, stop.signal).finally(() => { if (!stop.signal.aborted) setDrawn((n) => n + 1) }))
    return () => { stop.abort(new Error("closed")); got.current = null }
  }, [run, width, whole])

  // an own one is another picture with each version
  const version = useSyncExternalStore(own.subscribe, () => own.get().rows?.find((r) => `own.${r.id}` === ground)?.version ?? 0)
  const key = `${shape} ${ground} ${version} ${[...out].join(" ")}`
  useEffect(() => {
    const stop = new AbortController()
    let gone = false
    const make = async () => {
      const all = await Promise.all(got.current ?? [])
      await Promise.all([...[400, 500, 600].map((w) => document.fonts.load(`${w} 40px Geist`)), languages()])
      await new Promise((r) => setTimeout(r, 60))          // the texts have their colours
      if (gone) return
      let theme = document.documentElement.dataset.theme
      const wants = run.order.map((_, i) => Array.from({ length: times }, (_, r) => sideAt(run, i, r)).filter((at) => !out.has(at)))
      const set = (at: number, w: number) => { const el = texts.current!.children[at] as HTMLElement; el.dataset.theme = theme; el.style.fontFamily = sans(run.sides[at].text); el.style.width = `${w / LETTERS}px`; return el }
      const high = async (at: number, w: number) => { const g = all[at]; return g.text ? set(at, w).offsetHeight * LETTERS : g.shown ? (g.shown.h / g.shown.w) * w : 0 }
      const canvas = document.createElement("canvas"), x = canvas.getContext("2d")!, ratio = run.kind === "svg" ? Math.max(...await Promise.all(wants.flat().map((at) => high(at, 1)))) || 1 : wide ? 0.64 : run.kind === "text" ? 0.9 : 1.15
      const checked = run.sides.some((s) => verdictOf(s)), scale = run.hidden || !run.sides.some((s) => s.figures.tokens) ? 0 : scaleOf(run), measured = run.way === "measured" && !run.hidden ? `Speed measured alone at the engine${run.measured ? `, on ${measuredOn(run.measured)}${run.measured.mixed ? "; this changed in between" : ""}` : ""}` : "", p = await plan(x, { prompt: run.prompt, kind: run.kind, scale, checked, measured }, wants.map((w) => w.length), shape, ratio, (i, k, w) => high(wants[i][k], w))
      const size = Math.min(2, SIDE / p.h, Math.sqrt(AREA / (p.w * p.h))), seed = hash(run.prompt), house = GROUNDS.find((g) => g.id === ground), spec = specOf(p, seed, whos.map((w) => (w.look ? COLOURS[partsOf(w.look)[1]] : "")), Math.min(size, Math.sqrt(GROUND / (p.w * p.h))))
      const painted = house ? await paintOwn(house.id, spec, stop.signal) : await paintCode((await own.whole(ground.slice(4))).code ?? "", spec, stop.signal), style = styleOf(painted.dark, house?.slab, painted.accent ?? house?.accent)
      theme = style.theme
      const plates = await Promise.all(wants.map(async (ats, i): Promise<Plate> => {
        const who = whos[i], v = measured ? run.speeds[run.order[i]] : null, median = v?.median != null && times > 1 ? `median ${rateSaid(v.median)}` : "", tokens = spread(ats.map((at) => run.sides[at].figures.tokens))
        const outs = await Promise.all(ats.map(async (at, k): Promise<Out> => {
          const g = all[at]
          let of = g.shown
          if (g.text) {
            const el = set(at, p.places[i].outs[k].w), s = still(el), row = parseFloat(getComputedStyle(el).lineHeight) || 22
            of = { image: await stillImage(s, true), w: s.w, h: s.h, lines: Math.round(s.h / row) }
          }
          return { shown: of, why: who.hidden && g.why === run.sides[at].why ? "It was not finished." : g.why, size: run.kind === "html" && of ? `${of.w} px` : run.kind === "svg" ? /viewBox\s*=\s*["']\s*\S+?[\s,]+\S+?[\s,]+([\d.]+)[\s,]+([\d.]+)/i.exec(run.sides[at].text)?.slice(1).join(" × ") ?? "" : "", tokens: tokensOf(run.sides[at]), verdict: run.kind === "text" ? null : verdictOf(run.sides[at]), speed: run.sides[at].speed?.rate == null ? "" : rateSaid(run.sides[at].speed.rate) }
        }))
        return {
          name: who.hidden ? `Alias ${who.name}` : who.name, colour: who.look ? COLOURS[partsOf(who.look)[1]] : "", avatar: who.look ? await avatarOf(who.look).then(loaded).catch(() => undefined) : undefined, level: who.level, outs, gave: times,
          figures: median ? [...(v!.low === v!.high ? [] : [`${median} (${v!.low!.toFixed(1)} to ${v!.high!.toFixed(1)}, of ${v!.of})`]), median, rateSaid(v!.median!)] : !who.hidden && tokens && ats.length > 1 ? [`mean ${int(tokens.mean)} tokens${tokens.low === tokens.high ? "" : ` (${int(tokens.low)} to ${int(tokens.high)})`}`, `mean ${int(tokens.mean)}`] : [],
        }
      }))
      if (gone) return
      const d: Poster = { seed, prompt: run.prompt, kind: run.kind, about: `${{ text: "Text", html: "HTML", svg: "SVG" }[run.kind]}, ${n} aliases${times > 1 ? `, ${times} answers each` : ""}`, temperature: run.temperature, model: (run.model ?? "").split("/").at(-1)!, at: run.at * 1000, plates, scale, checked, measured }
      draw(canvas, d, p, painted.picture, style, size); painted.picture.close()
      const png = await new Promise<Blob | null>((r) => canvas.toBlob(r, "image/png"))
      if (gone) return
      if (!png) throw new Error("too large")
      setShown({ url: URL.createObjectURL(png), png, w: canvas.width, h: canvas.height, of: key })
    }
    setFault("")
    void make().catch((e) => { if (!gone) setFault(e instanceof Unpainted ? `This background could not be drawn: ${e.message}` : "This browser could not make the picture. Try another shape.") })
    return () => { gone = true; stop.abort(new Error("closed")) }
  }, [run, whos, width, wide, ground, version, shape, times, n, out, key])
  useEffect(() => () => { if (shown) URL.revokeObjectURL(shown.url) }, [shown])

  const name = `basalt-comparison-${run.prompt.normalize("NFD").replace(/[\u0300-\u036f]/g, "").replace(/đ/gi, "d").toLowerCase().replace(/[^a-z0-9]+/g, "-").slice(0, 40).replace(/^-|-$/g, "") || "picture"}.png`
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
    <Modal open onOpenChange={(o) => { if (!o) onClose() }} title="Share your comparison" description="One picture, made in this browser. It is sent nowhere until you do it." size="full" tall
      footer={<><span className="num mr-auto text-sm text-fg-3 max-sm:hidden">{shown && ready ? `${shown.w} × ${shown.h} px` : ""}</span>{sends ? <Button onClick={() => { void (file && navigator.share({ files: [file] }))?.catch(() => { /* closed again */ }) }}><IconShare2 />Share</Button> : null}<Button disabled={!ready} onClick={() => void copy()}><IconCopy />Copy</Button><Button variant="primary" disabled={!ready} onClick={download}><IconDownload />Download</Button></>}>
      <div className="flex h-full min-h-0 flex-col gap-3">
        <div className="flex flex-wrap gap-2">
          <Segmented<Shape> label="Shape" value={shape} onChange={setShape} options={[{ value: "wide", label: "Wide" }, { value: "tall", label: "Tall" }, { value: "full", label: run.kind === "text" ? "Whole text" : run.kind === "html" ? "Whole page" : "As tall as it needs" }]} />
        </div>
        {times > 1 ? (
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
        ) : null}
        <div className="flex min-h-0 flex-1 flex-col gap-3 lg:flex-row lg:gap-4">
        <GroundList value={ground} onChange={setGround} />
        <div data-still className={cn("grid min-h-0 min-w-0 flex-1 place-items-center overflow-auto bg-bg", !shown?.of.startsWith("full") && "grid-rows-1")}>
          {fault ? <p role="alert" className="p-6 text-center text-fg-2">{fault}</p> : shown ? <img src={shown.url} alt={`The comparison as a picture: ${run.prompt}`} aria-busy={!ready} className={cn("transition-opacity duration-200", !ready && "opacity-40", shown.of.startsWith("full") ? "w-full max-w-4xl" : "max-h-full max-w-full object-contain")} /> : <p role="status" className="p-6 text-fg-3">The picture is being made{run.kind === "text" ? "" : <span className="num">, {Math.min(drawn, run.sides.length)} of {run.sides.length} answers drawn</span>}</p>}
        </div>
        </div>
      </div>
      {/* The texts as they stand in the picture; seen by nobody here. Not in the dialog: it grows while it opens, and what is measured in it is too small then. */}
      {createPortal(
        <div ref={texts} aria-hidden="true" inert className="pointer-events-none fixed top-0 right-full">
          {run.sides.map((s, at) => <div key={at} className="bg-transparent text-fg [&_button]:hidden! [&_div]:overflow-visible! [&_pre]:overflow-visible! [&_pre]:whitespace-pre-wrap! [&_code]:whitespace-pre-wrap!" style={{ padding: EDGE }}><Markdown text={s.text} mend={false} /></div>)}
        </div>, document.body)}
    </Modal>
  )
}
