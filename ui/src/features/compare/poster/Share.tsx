// "Share your comparison": answers of it, and of others when they are wanted, as one picture, made here in the browser. Nothing is sent anywhere, and what is chosen is kept nowhere.
import { useEffect, useMemo, useRef, useState } from "react"
import { createPortal } from "react-dom"
import { IconPlus, IconX } from "@tabler/icons-react"
import { cn } from "cn"

import { Avatar, draw as avatarOf } from "@/components/avatar"
import { Button } from "@/components/ui/button"
import { languages } from "@/features/chat/highlight"
import { WINDOWS, type Width } from "@/features/chat/live-page"
import { Markdown } from "@/features/chat/markdown"
import { still, stillImage } from "@/features/chat/still"
import { sans } from "@/features/picture/letters"
import { paint } from "@/features/picture/paint"
import { PictureDialog, type Making, type Shape } from "@/features/picture/PictureDialog"
import { COLOURS, hash, partsOf } from "@/lib/avatar"
import { Grip, useArrange } from "../arrange"
import { levelBeside, whosOf, type Who } from "../Column"
import { codeOf, MOST, sideAt, slug, withFile, writerOf, type Run, type Side } from "../domain"
import { picture as pictureOf } from "../pictures"
import { useCompare } from "../store"
import { Add } from "./Add"
import { draw, INSET, plan, specOf, type Out, type Plate, type Poster, type Shown } from "./poster"
import { saidOf, type Picked } from "./said"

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

const whole = (run: Run): Run => ({ ...run, sides: run.sides.map(withFile) })
/** An answer among all that are in the dialog. */
const keyOf = (run: Run, at: number) => `${run.id}/${at}`
const nameOf = (w: Who) => (w.hidden ? `Alias ${w.name}` : w.name)
/** An alias with its answers that are in the picture. */
interface Chosen extends Picked { who: Who }
const isText = (run: Run, side: Side) => run.kind === "text" || (!!side.text.trim() && !codeOf(side.text, run.kind, false))

/** The columns of each comparison have numbers of their own in the one line of the dialog: this many apart. */
const APART = 100
/** `onArrange`: the columns of the comparison itself in another order; the page has the same one. */
export function Share({ run: given, width, onArrange, onClose }: { run: Run; width: Width; onArrange(order: number[]): void; onClose(): void }) {
  // all aliases in one line, those of other comparisons among them: only here, as the page has no place for them
  const [line, setLine] = useState<readonly number[]>(given.order), box = useRef<HTMLDivElement>(null), mine = (ids: readonly number[]) => ids.filter((id) => id < APART), own = mine(line).join()
  const arranged = useArrange(box, line, (next) => { setLine(next); if (mine(next).join() !== own) onArrange(mine(next)) })
  const plain = useMemo(() => whole(given), [given]), first = useMemo(() => ({ ...plain, order: own.split(",").map(Number) }), [plain, own]), [more, setMore] = useState<{ run: Run; from: number }[]>([]), [adds, setAdds] = useState(false), models = useCompare((s) => s.models)
  const [picks, setPicks] = useState<ReadonlySet<string>>(() => new Set(given.sides.map((_, at) => keyOf(given, at))))
  const texts = useRef<HTMLDivElement>(null), got = useRef(new Map<string, { text: string; picture: Promise<Got> }>()), life = useRef<AbortController | null>(null), [drawn, setDrawn] = useState<ReadonlySet<string>>(new Set())
  // letters go on from one comparison to the next, so that no two of them are the same
  const all = useMemo(() => {
    let letters = first.hidden ? first.order.length : 0
    return [{ run: first, from: 0, whos: whosOf(first, models ?? []) }, ...more.map(({ run, from }) => { const behind = letters; if (run.hidden) letters += run.order.length; return { run, from, whos: whosOf(run, models ?? [], behind) } })]
  }, [first, more, models])
  const each = new Map(all.flatMap(({ run, from, whos }) => whos.map((who, place) => [from + run.order[place], { run, who, place }] as const))), everyone = [...each.values()].map((c) => c.who)
  const cards: Chosen[] = line.map((id) => each.get(id)!).map((c) => ({ ...c, ats: Array.from({ length: c.run.times }, (_, r) => sideAt(c.run, c.place, r)).filter((at) => picks.has(keyOf(c.run, at))) })).filter((c) => c.ats.length)
  const keys = cards.flatMap((c) => c.ats.map((at) => keyOf(c.run, at))), lead = cards.some((c) => c.run === first) ? first : cards[0].run, kind = first.kind, alone = cards.length === 1

  // each is drawn once, when it is first wanted: another choice draws only what is new in it
  useEffect(() => {
    const stop = life.current = new AbortController(), had = got.current
    return () => { stop.abort(new Error("closed")); had.clear(); setDrawn(new Set()) }
  }, [width])
  useEffect(() => {
    const { signal } = life.current!
    for (const c of cards) for (const at of c.ats) {
      const key = keyOf(c.run, at), side = c.run.sides[at]
      if (got.current.get(key)?.text === side.text) continue
      const p = picture(c.run, side, width, signal).finally(() => { if (!signal.aborted) setDrawn((d) => new Set(d).add(key)) })
      got.current.set(key, { text: side.text, picture: p }); p.catch(() => { /* closed before anybody asked for it */ })
    }
  }, [keys.join(" "), first, width])

  const make = async ({ shape, ground, canvas, signal }: Making) => {
    const shots = new Map(await Promise.all(keys.map(async (k) => [k, await got.current.get(k)!.picture] as const)))
    await Promise.all([...[400, 500, 600].map((w) => document.fonts.load(`${w} 40px Geist`)), languages()])
    await new Promise((r) => setTimeout(r, 60))          // the texts have their colours
    signal.throwIfAborted()
    let theme = document.documentElement.dataset.theme
    const letters = LETTERS[shape], edge = INSET / letters, shot = (c: Chosen, at: number) => shots.get(keyOf(c.run, at))!
    const set = (c: Chosen, at: number, w: number) => { const el = texts.current!.querySelector<HTMLElement>(`[data-of="${keyOf(c.run, at)}"]`)!; el.dataset.theme = theme; el.style.fontFamily = sans(c.run.sides[at].text); el.style.padding = `${edge}px`; el.style.width = `${w / letters}px`; return el }
    const high = async (c: Chosen, at: number, w: number) => { const g = shot(c, at); return g.text ? set(c, at, w).offsetHeight * letters : g.shown ? (g.shown.h / g.shown.w) * w : 0 }
    const x = canvas.getContext("2d")!, ratio = kind === "svg" ? Math.max(...await Promise.all(cards.flatMap((c) => c.ats.map((at) => high(c, at, 1))))) || 1 : kind === "text" ? 0.9 : WINDOWS[width].h / WINDOWS[width].w
    const said = saidOf(cards, lead), seed = hash(lead.prompt)
    const plates = await Promise.all(said.cards.map(async (card, i): Promise<Plate> => {
      const c = cards[i], { who } = c
      return { ...card, name: nameOf(who), colour: who.look ? COLOURS[partsOf(who.look)[1]] : "", avatar: who.look ? await avatarOf(who.look).then(loaded).catch(() => undefined) : undefined,
        outs: card.outs.map((told, k): Out => {
          const side = c.run.sides[c.ats[k]], g = shot(c, c.ats[k]), of = g.shown
          return { ...told, shown: of, why: who.hidden && g.why === side.why ? "It was not finished." : g.why, size: kind === "html" && of ? `${of.w} px` : kind === "svg" ? /viewBox\s*=\s*["']\s*\S+?[\s,]+\S+?[\s,]+([\d.]+)[\s,]+([\d.]+)/i.exec(side.text)?.slice(1).join(" × ") ?? "" : "" }
        }) }
    }))
    const runs = [...new Set(cards.map((c) => c.run))], times = Math.min(...runs.map((r) => r.times)), made = [...new Set(cards.flatMap((c) => (c.who.hidden ? c.run.order : [c.run.order[c.place]]).map((at) => writerOf(c.run, at).base)))]
    const about = [{ text: "Text", html: "HTML", svg: "SVG" }[kind], alone ? "" : `${cards.length} aliases`, alone ? (cards[0].ats.length > 1 ? `${cards[0].ats.length} answers` : "") : times > 1 && runs.every((r) => r.times === times) ? `${times} answers each` : "", runs.length > 1 ? `from ${runs.length} comparisons` : ""].filter(Boolean).join(", ")
    // a name that somebody gave it; without one the server has the beginning of the prompt there
    const plain = (t: string) => t.replace(/[\s…]+/g, " ").trim(), title = plain(lead.prompt).startsWith(plain(lead.title)) ? "" : lead.title
    const d: Poster = { seed, title, about, prompt: lead.prompt, kind, same: said.same, measured: said.measured, model: made.length < 3 ? made.filter(Boolean).join(" and ") : "", at: Math.max(...runs.map((r) => r.at)) * 1000, plates, scale: said.scale }
    const p = await plan(x, d, shape, ratio, (i, k, w) => high(cards[i], cards[i].ats[k], w))
    const size = Math.min(2, SIDE / p.h, Math.sqrt(AREA / (p.w * p.h))), spec = specOf(p, seed, plates.map((q) => q.colour), Math.min(size, Math.sqrt(GROUND / (p.w * p.h))))
    const { picture, style } = await paint(ground, spec, signal)
    theme = style.theme
    // the texts, in the letters and colours that they have there
    for (const [i, q] of plates.entries()) for (const [k, o] of q.outs.entries()) if (shot(cards[i], cards[i].ats[k]).text) {
      const el = set(cards[i], cards[i].ats[k], p.places[i].outs[k].w), s = still(el), row = parseFloat(getComputedStyle(el).lineHeight) || 22
      o.shown = { image: await stillImage(s, true), w: s.w, h: s.h, lines: Math.round(s.h / row) }
    }
    signal.throwIfAborted()
    draw(canvas, d, p, picture, style, size)
  }

  const change = (run: Run, ats: number[]) => { const next = new Set(picks); for (const at of ats) if (!next.delete(keyOf(run, at))) next.add(keyOf(run, at)); setPicks(next) }
  const full = cards.length >= MOST
  return (
    <>
      <PictureDialog title="Share your comparison" alt={`${alone ? "An answer" : "The comparison"} as a picture: ${lead.prompt}`} file={`basalt-${alone ? "answer" : "comparison"}-${slug(lead.prompt) || "picture"}.png`} of={`${cards.map((c) => `${c.who.name}/${c.who.look}`).join(" ")} ${keys.join(" ")}`} make={make} onClose={onClose}
        shapes={[{ value: "wide", label: "Wide" }, { value: "tall", label: "Tall" }, { value: "full", label: kind === "text" ? "Whole text" : kind === "html" ? "Whole page" : "As tall as it needs" }]}
        making={kind === "text" ? undefined : `${keys.filter((k) => drawn.has(k)).length} of ${keys.length} answers drawn`} above={(
          <div className="flex max-h-32 shrink-0 flex-wrap max-sm:max-h-42 items-center gap-x-2 gap-y-1.5 overflow-y-auto text-sm">
            <span className="text-fg-3">Answers in it</span>
            <div ref={box} {...arranged.hold} role="group" aria-label="Answers in it" className="flex min-w-0 flex-wrap items-center gap-x-2 gap-y-1.5">
              {arranged.laid.map((id) => ({ id, c: each.get(id) })).map(({ id, c }) => c && (
                <div key={id} data-item={id} data-handle="" style={{ order: arranged.at(id) }} className="relative flex max-w-full min-w-0 cursor-grab items-center rounded-md bg-surface pl-1.5 select-none active:cursor-grabbing data-[held]:z-10 data-[held]:shadow-float">
                  <Choice {...c} level={levelBeside(c.who, everyone)} from={c.run === first ? "" : c.run.title} picks={picks} only={keys.length === 1} full={full} onChange={(ats) => change(c.run, ats)} />
                </div>
              ))}
            </div>
            {arranged.said}
            <Button size="sm" variant="ghost" onClick={() => setAdds(true)}><IconPlus />Add from another comparison</Button>
            {more.map(({ run, from }) => (
              <span key={run.id} className="flex items-center text-fg-3"><span className="max-w-48 truncate" title={run.title}>From {run.title}</span>
                <button type="button" aria-label={`Take out all of ${run.title}`} title="Take all of them out" disabled={cards.every((c) => c.run === run)} onClick={() => { setMore(more.filter((m) => m.run !== run)); setLine(line.filter((id) => id < from || id >= from + APART)); setPicks(new Set([...picks].filter((p) => !p.startsWith(`${run.id}/`)))) }} className="grid size-7 place-items-center rounded-md hover:bg-hover hover:text-fg disabled:opacity-40"><IconX className="size-4" /></button></span>
            ))}
          </div>
        )} />
      {adds ? <Add kind={kind} width={width} not={all.map((a) => a.run.id)} room={MOST - cards.length} onClose={() => setAdds(false)} onAdd={(run, ats) => { const from = (more.at(-1)?.from ?? 0) + APART; setMore([...more, { run: whole(run), from }]); setLine([...line, ...run.order.map((column) => from + column)]); setPicks(new Set([...picks, ...ats.map((at) => keyOf(run, at))])); setAdds(false) }} /> : null}
      {/* The texts as they stand in the picture; seen by nobody here. Not in the dialog: it grows while it opens, and what is measured in it is too small then. */}
      {createPortal(
        <div ref={texts} aria-hidden="true" inert className="pointer-events-none fixed top-0 right-full">
          {cards.flatMap((c) => c.ats.filter((at) => isText(c.run, c.run.sides[at])).map((at) => <div key={keyOf(c.run, at)} data-of={keyOf(c.run, at)} className="bg-transparent text-fg [&_button]:hidden! [&_div]:overflow-visible! [&_pre]:overflow-visible! [&_pre]:whitespace-pre-wrap! [&_code]:whitespace-pre-wrap!"><Markdown text={c.run.sides[at].text} mend={false} /></div>))}
        </div>, document.body)}
    </>
  )
}

/** An alias in the dialog: in the picture or not, and with several answers which of them. `level`: how much it thinks, where that tells it from another. `from`: the other comparison that it is of. `only`: one answer is left in all. */
function Choice({ run, who, level, from, place, picks, only, full, onChange }: { run: Run; who: Who; level: string; from: string; place: number; picks: ReadonlySet<string>; only: boolean; full: boolean; onChange(ats: number[]): void }) {
  const ats = Array.from({ length: run.times }, (_, r) => sideAt(run, place, r)), ons = ats.map((at) => picks.has(keyOf(run, at))), some = ons.some(Boolean), name = [nameOf(who), level, from && `from ${from}`].filter(Boolean).join(", ")
  const why = (on: boolean) => (on ? (only ? "One answer stays" : "Leave it out") : !some && full ? `There is room for ${MOST} aliases` : "Take it in"), off = (on: boolean) => (on ? only : !some && full)
  const look = (on: boolean) => cn("h-7 rounded-md border transition-colors disabled:cursor-default", on ? "border-line-strong bg-raised font-medium" : "border-line text-fg-3 line-through enabled:hover:text-fg", !on && off(on) && "opacity-50")
  const face = <>{who.look ? <Avatar look={who.look} size={18} /> : null}<span className="max-w-40 truncate">{nameOf(who)}</span>{level ? <span className="shrink-0 font-normal text-fg-3">{level}</span> : null}{from ? <span className="max-w-28 truncate font-normal text-fg-3" title={from}>{from}</span> : null}</>
  const grip = <Grip name={name} className="mr-1 h-7" />
  if (run.times === 1) return <>{grip}<button type="button" aria-label={name} aria-pressed={some} disabled={off(some)} title={why(some)} onClick={() => onChange(ats)} className={cn(look(some), "flex min-w-0 items-center gap-1.5 px-2")}>{face}</button></>
  return (
    <span role="group" aria-label={name} className="flex min-w-0 items-center gap-1 pr-1">
      {grip}
      <span className={cn("mr-0.5 flex min-w-0 items-center gap-1.5", some ? "text-fg-2" : "text-fg-3")}>{face}</span>
      {ats.map((at, r) => <button key={r} type="button" aria-label={`Answer ${r + 1}`} aria-pressed={ons[r]} disabled={off(ons[r])} title={why(ons[r])} onClick={() => onChange([at])} className={cn(look(ons[r]), "num w-7 shrink-0")}>{r + 1}</button>)}
    </span>
  )
}
