/** A small moving picture for each part of an alias: it draws what the settings beside it do, with their present values. Words say the same, so it is hidden from screen readers. */
import type { CSSProperties, ReactNode } from "react"
import { cn } from "cn"
import type { LoopGuardMode, MissedQ2 } from "./domain"

const at = (i: number, more?: CSSProperties) => ({ "--i": i, ...more }) as CSSProperties
/** A fixed shuffle: the same cells every time. */
const mixed = (i: number, n: number) => (i * 73 + 29) % n

function Frame({ children, className }: { children: ReactNode; className?: string }) {
  return (
    <svg aria-hidden="true" viewBox="0 0 176 88" fill="none" className={cn("h-22 w-44 shrink-0 text-fg-3", className)}>{children}</svg>
  )
}

const COLS = 16, CELLS = 128, PICKS = 10
/**
 * The experts of a layer. Kept ones stand out, and only these light up in turn, as a token's picks do.
 * `auto`: first the prompt lights up all of them, then the reply stays with the kept.
 */
export function ExpertsArt({ share, auto }: { share: number; auto?: boolean }) {
  const kept = Math.max(PICKS, Math.round(CELLS * share))
  const cell = (i: number, className: string) => <rect key={i} x={4 + (i % COLS) * 10.6} y={3 + Math.floor(i / COLS) * 10.4} width="8" height="8" rx="1.5" className={className} />
  const all = Array.from({ length: CELLS }, (_, i) => i)
  // whole groups light up, not each cell for itself: a few layers instead of hundreds
  return (
    <Frame>
      {all.map((i) => cell(i, cn("transition-[opacity,fill] duration-500", mixed(i, CELLS) < kept ? "fill-gpu0 opacity-40" : "fill-fg-3 opacity-15")))}
      {auto ? Array.from({ length: COLS }, (_, c) => <g key={c} className="art-read fill-read" style={at(c)}>{all.filter((i) => i % COLS === c).map((i) => cell(i, ""))}</g>) : null}
      {[0, 1, 2, 3].map((turn) => <g key={turn} className={cn("fill-ember", auto ? "art-pick-late" : "art-pick")} style={at(turn)}>{all.filter((i) => mixed(i, CELLS) < Math.min(kept, 4 * PICKS) && mixed(i, CELLS) % 4 === turn).map((i) => cell(i, ""))}</g>)}
    </Frame>
  )
}

/** Experts by weight for a sure word and one that spreads; `fewest` for the first, `most` for the second. */
export function SpreadArt({ fewest, most }: { fewest: number; most: number }) {
  return (
    <Frame>
      {[0.68, 0.93].map((fall, row) => {
        const uses = row ? most : fewest
        return Array.from({ length: 16 }, (_, i) => {
          const h = 32 * fall ** i + 3, y = 38 + row * 44 - h
          return (
            <g key={`${row}-${i}`}>
              <rect x={4 + i * 10.6} y={y} width="8" height={h} rx="1.5" className={cn("transition-[opacity,fill] duration-500", i < uses ? "fill-gpu0 opacity-45" : "fill-fg-3 opacity-15")} />
              {i < uses ? <rect x={4 + i * 10.6} y={y} width="8" height={h} rx="1.5" className="art-pulse fill-ember" style={at(i)} /> : null}
            </g>
          )
        })
      })}
    </Frame>
  )
}

/** One expert that no card holds, for a certain token and three guessed ones: whole or as its thin 2-bit copy it goes from RAM to the CPU. */
export function MissedArt({ use }: { use: MissedQ2 }) {
  const full = 40, thin = 9, last = use === "off" ? full : thin
  return (
    <Frame>
      {[0, 1, 2, 3].map((i) => {
        const x = 6 + i * 23, h = use === "all" || (use === "drafts" && i > 0) ? thin : full
        return (
          <g key={i}>
            <circle cx={x + 8} cy="14" r="4" className={i ? "stroke-ember" : "fill-ember"} strokeDasharray={i ? "2 2" : undefined} />
            <rect x={x} y={72 - full} width="16" height={full} rx="2" className="stroke-line-strong" strokeDasharray="3 3" />
            <rect x={x} y="32" width="16" height={full} rx="2" style={{ transform: `scaleY(${h / full})` }} className="origin-bottom fill-ram opacity-45 transition-transform duration-500 [transform-box:fill-box]" />
          </g>
        )
      })}
      <path d="M4 78h92" className="stroke-line-strong" />
      <rect x="124" y="30" width="44" height="44" rx="5" className="fill-raised stroke-line-strong" />
      {[0, 1, 2].map((i) => <path key={i} d={`M${135 + i * 11} 24v6M${135 + i * 11} 74v6`} className="stroke-line-strong" />)}
      <rect x="131" y="37" width="30" height="30" rx="2.5" className="art-pulse fill-ram" style={{ animationDuration: "3.2s", animationDelay: "0.5s" }} />
      <rect key={use} x="76" y={72 - last} width="16" height={last} rx="2" className="art-go fill-ram" />
    </Frame>
  )
}

/** Ten experts answer for each word. Quality waits for all; performance leaves out the light ones, sooner those that no card holds. */
export function QualityArt({ performance }: { performance: boolean }) {
  return (
    <Frame>
      {Array.from({ length: PICKS }, (_, i) => {
        const h = 60 * 0.8 ** i + 6, skipped = performance && i >= 7
        return (
          <g key={i} className={cn("transition-opacity duration-500", skipped && "opacity-25")}>
            <rect x={6 + i * 16.6} y={76 - h} width="11" height={h} rx="2" className={skipped ? "stroke-fg-3" : "fill-gpu1 opacity-45"} strokeDasharray={skipped ? "2 2" : undefined} />
            {skipped ? null : <rect x={6 + i * 16.6} y={76 - h} width="11" height={h} rx="2" className="art-pulse fill-gpu1" style={at(i)} />}
          </g>
        )
      })}
      <path d="M4 80h168" className="stroke-line-strong" />
    </Frame>
  )
}

/** Ten experts answer for each word, the last ones from RAM. `swapped`: for so many of them one on a card steps in. */
export function PriorArt({ swapped }: { swapped: number }) {
  return (
    <Frame>
      {Array.from({ length: PICKS }, (_, i) => {
        const h = 60 * 0.8 ** i + 6, ram = i >= 6, card = !ram || i >= PICKS - swapped
        return (
          <g key={i}>
            {ram && card ? <rect x={6 + i * 16.6} y={74 - h} width="11" height={h + 2} rx="2" className="stroke-fg-3" strokeDasharray="2 2" /> : null}
            <rect x={6 + i * 16.6} y={76 - (ram && card ? h - 3 : h)} width="11" height={ram && card ? h - 3 : h} rx="2" className={cn("art-pulse transition-colors duration-500", card ? "fill-gpu1" : "fill-ram")} style={at(i)} />
          </g>
        )
      })}
      <path d="M4 80h168" className="stroke-line-strong" />
    </Frame>
  )
}

/** Thinking as lines of text; a template puts a heading before each part of them. */
export function ThinkingArt({ shares }: { shares: number[] }) {
  const parts = shares.length ? shares : [1], lines = 10 - (shares.length ? parts.length : 0), all = parts.reduce((a, b) => a + b, 0)
  let y = 4, n = 0
  return (
    <Frame>
      {parts.flatMap((share, i) => {
        const color = shares.length ? { fill: `var(--p${i})` } : undefined, own = Math.max(1, Math.round((share / all) * lines)), out: ReactNode[] = []
        if (shares.length) { out.push(<rect key={`h${i}`} x="8" y={y} width="62" height="6" rx="1.5" style={color} />); y += 8.4 }
        for (let k = 0; k < own && y < 84; k++, n++, y += 8.4) out.push(<rect key={`${i} ${k}`} x="8" y={y + 1} width={158 - ((n * 37) % 60)} height="3.5" rx="1.5" className={cn("art-write", !shares.length && "fill-fg-3")} style={at(n, { ...color, fillOpacity: 0.45 })} />)
        return out
      })}
    </Frame>
  )
}

/** Several templates side by side, each a column of its phases; the first stands for the one that is picked. */
export function PickArt({ among }: { among: number[][] }) {
  const wide = 158 / Math.max(1, among.length)
  return (
    <Frame>
      {among.map((shares, c) => {
        const all = shares.reduce((a, b) => a + b, 0) || 1
        let y = 6
        return shares.map((share, i) => {
          const h = (share / all) * 74, at = y
          y += h
          return <rect key={`${c} ${i}`} x={9 + c * wide} y={at} width={wide - 6} height={Math.max(2, h - 2)} rx="1.5" style={{ fill: `var(--p${i})`, fillOpacity: c ? 0.25 : 0.9 }} />
        })
      })}
    </Frame>
  )
}

/** The modes as bars, each longer than the one before: those the alias has are filled, the one it begins with is marked. */
export function ModesArt({ levels, on, start, by }: { levels: readonly string[]; on: readonly string[]; start: string; by?: "decision" | "model" }) {
  const wide = 158 / Math.max(1, levels.length), x = (i: number) => 9 + i * wide, at0 = Math.max(0, levels.indexOf(start))
  return (
    <Frame>
      {levels.map((m, i) => {
        const h = 6 + (i / Math.max(1, levels.length - 1)) * 48, has = on.includes(m), bar = { x: x(i), y: 80 - h, width: wide - 6, height: h, rx: 2 }
        return (
          <g key={m}>
            <rect {...bar} className={has ? "fill-ember stroke-ember" : "fill-raised stroke-line-strong"} fillOpacity={!has ? undefined : m === start ? 0.6 : 0.2} />
            {has && by ? <rect {...bar} className="art-pulse fill-ember" fillOpacity="0.3" style={at(i)} /> : null}
          </g>
        )
      })}
      {by ? <path d={`M${x(at0) + 4} 14h${Math.max(12, 158 - at0 * wide - 20)}m-5-5 5 5-5 5${by === "model" ? `M${x(at0) + 9} 9l-5 5 5 5` : ""}`} className="stroke-ember" /> : null}
    </Frame>
  )
}

/** A chat as a row of messages with a change of level at the last one: only that is read, or all of them again. */
/** A reply that says the same again and again: cut off, only watched, or left to run. */
export function GuardArt({ mode }: { mode: LoopGuardMode }) {
  return (
    <Frame>
      {Array.from({ length: 6 }, (_, i) => {
        const gone = mode === "full" && i > 2
        return (
          <g key={i} className={cn("transition-opacity duration-500", gone && "opacity-25")}>
            {[14, 9].map((w, k) => <rect key={k} x={6 + i * 28 + k * 15} y="38" width={k ? w - 1 : w} height="12" rx="2" className={gone ? "stroke-fg-3" : "fill-ember opacity-45"} strokeDasharray={gone ? "2 2" : undefined} />)}
            {gone ? null : <rect x={6 + i * 28} y="38" width="23" height="12" rx="2" className="art-pulse fill-ember" style={at(i)} />}
          </g>
        )
      })}
      {mode === "full" ? <path d="M88 26v36" strokeWidth="2" className="stroke-fg" /> : mode === "observe" ? <path d="M6 62h164" strokeDasharray="3 3" className="stroke-fg" /> : null}
    </Frame>
  )
}

export function SwitchArt({ on }: { on: boolean }) {
  return (
    <Frame>
      {[0, 1, 2, 3, 4].map((i) => (
        <g key={i}>
          <rect x={10 + i * 32} y="36" width="26" height="20" rx="3" className="fill-raised stroke-line-strong" />
          {!on || i === 4 ? <rect x={10 + i * 32} y="36" width="26" height="20" rx="3" className="art-pulse fill-ember stroke-ember" fillOpacity="0.25" style={at(on ? 0 : i)} /> : null}
        </g>
      ))}
      <path d={on ? "M151 14v14m-5-5 5 5 5-5" : "M23 14v14m-5-5 5 5 5-5"} className="stroke-ember" />
      <path d="M10 70h154" strokeDasharray="3 3" className="stroke-line-strong" />
    </Frame>
  )
}

/** Three turns of a talk become one text for the model; with a template of one's own the marks between them are drawn in its colour. */
export function TemplateArt({ own }: { own: boolean }) {
  return (
    <Frame>
      {[0, 1, 2].map((i) => <rect key={i} x={i === 1 ? 14 : 6} y={12 + i * 23} width="46" height="16" rx="4" className="fill-raised stroke-line-strong" />)}
      <path d="M70 44h22m-5-5 5 5-5 5" className="stroke-fg-3" />
      <rect x="102" y="6" width="68" height="76" rx="3" className="stroke-line-strong" />
      {[0, 1, 2].map((i) => (
        <g key={i}>
          <rect x="108" y={12 + i * 23} width="20" height="5" rx="1.5" className={cn("art-pulse", own ? "fill-ember" : "fill-fg-3")} style={at(i)} />
          <rect x="108" y={21 + i * 23} width={[52, 38, 46][i]} height="4" rx="1.5" className="fill-line-strong" />
        </g>
      ))}
    </Frame>
  )
}

/** A word goes up through the layers; looped, it goes round once more. */
export function LoopArt({ on }: { on: boolean }) {
  return (
    <Frame>
      {[0, 1, 2, 3, 4].map((i) => <rect key={i} x="52" y={68 - i * 14} width="72" height="8" rx="2" className="fill-raised stroke-line-strong" />)}
      <path d="M124 12h14a10 10 0 0 1 10 10v44a10 10 0 0 1-10 10h-14" strokeDasharray="3 3" className={cn("stroke-ember transition-opacity duration-500", on ? "opacity-80" : "opacity-0")} />
      <circle cx="88" cy="76" r="4" className={cn("fill-ember", on ? "art-loop" : "art-climb")} />
    </Frame>
  )
}

/** The model with a thin layer on it for each adapter, in the order they apply. */
export function AdaptersArt({ strengths }: { strengths: number[] }) {
  const shown = strengths.slice(0, 5)
  return (
    <Frame>
      <path d="M88 44 160 62 88 80 16 62Z" className="fill-raised stroke-line-strong" />
      {shown.map((w, i) => (
        <g key={i} className="art-drop" style={at(i)}>
          <path d={`M88 ${32 - i * 7} 160 ${50 - i * 7} 88 ${68 - i * 7} 16 ${50 - i * 7}Z`} className="fill-ember stroke-ember" fillOpacity={Math.min(0.5, 0.12 + 0.2 * Math.abs(w))} strokeOpacity="0.8" />
        </g>
      ))}
      <path d="M88 44 160 62 88 80 16 62Z" className="art-pulse stroke-ember" />
    </Frame>
  )
}

/** The instructions stand before every message. */
export function InstructionsArt({ length }: { length: number }) {
  const lines = length === 0 ? 0 : Math.min(4, 1 + Math.floor(length / 400))
  return (
    <Frame>
      <rect x="10" y="6" width="100" height={14 + lines * 9} rx="4" className={lines ? "fill-raised stroke-ember" : "stroke-line-strong"} strokeDasharray={lines ? undefined : "3 3"} />
      {Array.from({ length: lines }, (_, i) => <rect key={i} x="18" y={14 + i * 9} width={84 - (i % 3) * 18} height="3.5" rx="1.75" className="art-write fill-ember" style={at(i)} />)}
      <g className="art-arrive"><rect x="66" y="64" width="100" height="18" rx="4" className="fill-raised stroke-read" /><rect x="74" y="71" width="60" height="3.5" rx="1.75" className="fill-read" /></g>
    </Frame>
  )
}

/** Skills wait on the shelf and one is opened when it is needed; those always loaded are open all the time. */
export function SkillsArt({ forced }: { forced: boolean[] }) {
  const shown = forced.slice(0, 6)
  return (
    <Frame>
      <path d="M8 78h160" className="stroke-line-strong" />
      {(shown.length ? shown : [null, null, null]).map((f, i) => (
        <g key={i} className={f === false ? "art-lift" : undefined} style={at(i)}>
          <rect x={14 + i * 26} y={f ? 24 : 42} width="20" height="34" rx="2.5" strokeDasharray={f === null ? "3 3" : undefined} className={f === null ? "stroke-line-strong" : f ? "fill-raised stroke-ok" : "fill-raised stroke-fg-3"} />
          {f === null ? null : [0, 1, 2].map((l) => <path key={l} d={`M${18 + i * 26} ${(f ? 32 : 50) + l * 6}h12`} className={f ? "stroke-ok" : "stroke-fg-3"} />)}
        </g>
      ))}
    </Frame>
  )
}

/** Notes go to and fro between the alias and a store: the shared one, or its own behind a wall. */
export function NotesArt({ on, own }: { on: boolean; own: boolean }) {
  return (
    <Frame>
      <circle cx="28" cy="44" r="13" className="fill-raised stroke-ember" />
      <path d="M44 44h70" strokeDasharray="2 4" className={on ? "stroke-fg-3" : "stroke-line"} />
      <g className={cn("transition-opacity duration-500", !on && "opacity-25")}>
        {[0, 1, 2].map((i) => <rect key={i} x="120" y={18 + i * 19} width="40" height="14" rx="2.5" className={cn("fill-raised", own ? "stroke-ember" : "stroke-ram")} />)}
        {own ? <rect x="112" y="9" width="56" height="70" rx="6" className="stroke-ember" strokeDasharray="4 3" /> : null}
      </g>
      {on ? <><rect x="46" y="37" width="9" height="6" rx="1" className="art-go fill-ram" /><rect x="46" y="46" width="9" height="6" rx="1" className="art-come fill-read" /></> : null}
    </Frame>
  )
}

/** The two ways to knowledge: pages on a shelf that the model goes to and comes back from, and names that light up in the table under it. */
export function KnowledgeArt({ lookUp, pack }: { lookUp: boolean; pack: boolean }) {
  return (
    <Frame>
      <circle cx="28" cy="30" r="13" className="fill-raised stroke-ember" />
      <path d="M44 30h70" strokeDasharray="2 4" className={lookUp ? "stroke-fg-3" : "stroke-line"} />
      <g className={cn("transition-opacity duration-500", !lookUp && "opacity-30")}>
        {[0, 1, 2].map((i) => <g key={i}><rect x={118 + i * 18} y="13" width="14" height="34" rx="2" className={cn("fill-raised", lookUp ? "stroke-ram" : "stroke-line-strong")} /><path d={`M${121 + i * 18} 21h8M${121 + i * 18} 27h8M${121 + i * 18} 33h5`} className={lookUp ? "stroke-ram" : "stroke-line-strong"} /></g>)}
      </g>
      {lookUp ? <><rect x="46" y="23" width="9" height="5" rx="1" className="art-go fill-ember" /><rect x="46" y="32" width="9" height="5" rx="1" className="art-come fill-ram" /></> : null}
      <path d="M28 44v18" strokeDasharray="2 4" className={pack ? "stroke-fg-3" : "stroke-line"} />
      {Array.from({ length: 15 }, (_, i) => <rect key={i} x={8 + i * 10.8} y="66" width="8.4" height="12" rx="1.5" className={cn("transition-[opacity,fill] duration-500", pack && i % 4 === 1 ? "fill-ok opacity-45" : "fill-fg-3 opacity-15")} />)}
      {pack ? [1, 5, 9, 13].map((i, n) => <rect key={i} x={8 + i * 10.8} y="66" width="8.4" height="12" rx="1.5" className="art-pick fill-ok" style={at(n)} />) : null}
    </Frame>
  )
}

/** While it writes, the model calls a tool and goes on with what comes back. */
export function ToolsArt({ on, of }: { on: number; of: number }) {
  const shown = Math.min(5, of), lit = of ? Math.ceil((shown * on) / of) : 0
  return (
    <Frame>
      <circle cx="28" cy="44" r="13" className="fill-raised stroke-ember" />
      {Array.from({ length: shown }, (_, i) => {
        const y = shown === 1 ? 44 : 10 + (i * 68) / (shown - 1), use = i < lit
        return (
          <g key={i}>
            <path d={`M42 44C80 44 90 ${y} 130 ${y}`} className={use ? "stroke-line-strong" : "stroke-line"} />
            {use ? <path d={`M42 44C80 44 90 ${y} 130 ${y}`} pathLength="100" strokeDasharray="8 100" strokeWidth="2.5" strokeLinecap="round" className="art-call stroke-ember" style={at(i)} /> : null}
            <rect x="132" y={y - 6.5} width="24" height="13" rx="3" className={cn("fill-raised", use ? "stroke-ok" : "stroke-line-strong opacity-40")} />
          </g>
        )
      })}
    </Frame>
  )
}

/** The picture beside what it means, over the settings of a part. */
export function Explained({ art, children }: { art: ReactNode; children: ReactNode }) {
  return (
    <div className="flex items-center gap-x-5 gap-y-2 max-sm:flex-col max-sm:items-start">
      {art}<div className="min-w-0 flex-1 text-sm text-pretty text-fg-2">{children}</div>
    </div>
  )
}
