// An answer: whose it is, what it does now, its output and its figures; and the head over all answers of one alias.
import { memo } from "react"
import { IconArrowsMaximize, IconCopy, IconPlayerStopFilled, IconReload } from "@tabler/icons-react"
import { cn } from "cn"

import { Avatar } from "@/components/avatar"
import { Progress } from "@/components/motion"
import { Badge, Status, type Tone } from "@/components/ui/badge"
import { IconButton } from "@/components/ui/button"
import { copy } from "@/features/chat/copy"
import type { Width } from "@/features/chat/live-view"
import { duration, fixed, int, percent } from "@/lib/format"
import { useNow } from "@/lib/useNow"
import { codeOf, isOver, letter, spread, type Kind, type Side, type State } from "./domain"
import { Output, type View } from "./Output"

const SAID: Record<State, { word: string; tone: Tone; live?: boolean }> = {
  queued: { word: "Waits", tone: "neutral" }, waits: { word: "Waits", tone: "neutral" }, reads: { word: "Reads", tone: "read", live: true }, thinks: { word: "Thinks", tone: "ember", live: true },
  writes: { word: "Writes", tone: "ember", live: true }, done: { word: "Done", tone: "ok" }, stopped: { word: "Stopped", tone: "neutral" }, failed: { word: "Failed", tone: "err" },
}
/** Who a column is, as far as it may be said. */
export interface Who { name: string; look?: string; level: string; /** The names are hidden: `name` is a letter and nothing else tells who it is. */ hidden: boolean; place: number }

/** What it does now. With the names hidden, reading and thinking are not told apart: an alias that never thinks would show itself. */
export function Doing({ side, hidden }: { side: Side; hidden: boolean }) {
  const s = SAID[side.state], shy = hidden && !isOver(side.state) && side.state !== "queued" && side.state !== "waits"
  return <Status tone={shy ? "ember" : s.tone} live={s.live} className="text-sm text-fg-2">{shy ? "At work" : s.word}{!shy && side.state === "reads" && side.read !== undefined ? <span className="num text-fg-3">{percent(side.read)}</span> : null}</Status>
}
export function Name({ who, size = 26 }: { who: Who; size?: number }) {
  return (
    <span className="flex min-w-0 items-center gap-2">
      {who.hidden ? <span aria-hidden="true" className="grid shrink-0 place-items-center rounded-full bg-raised font-semibold" style={{ width: size, height: size }}>{who.name}</span> : <Avatar look={who.look} size={size} />}
      <span className="truncate font-semibold" title={who.name}>{who.hidden ? `Alias ${who.name}` : who.name}</span>
      {who.level && !who.hidden ? <Badge>{who.level}</Badge> : null}
    </span>
  )
}

export const Column = memo(function Column({ kind, side, who, round, bare = false, view, width, locked, onStop, onAgain, onLarge }: {
  kind: Kind; side: Side; who: Who; round: number; /** The head over it says whose it is. */ bare?: boolean; view: View; width: Width; /** Another run is at work. */ locked: boolean; onStop(place: number, round: number): void; onAgain(place: number, round: number): void; onLarge(place: number, round: number): void
}) {
  const over = isOver(side.state), has = !!side.text.trim()
  const title = `Output ${letter(who.place)}${round ? `, answer ${round + 1}` : ""}`, name = who.hidden ? `Alias ${who.name}` : `${who.name}${who.level ? `, ${who.level}` : ""}`
  return (
    <section aria-label={bare ? `${name}, answer ${round + 1}` : name} className="arrive relative flex h-full min-h-0 min-w-0 flex-col hud hud-solid">
      <header className={cn("flex shrink-0 items-center gap-2 border-b border-line pr-1.5 pl-3", bare ? "h-10" : "h-12")}>
        {bare ? <span className="num font-semibold text-fg-2">{round + 1}</span> : <Name who={who} />}
        <span className="ml-auto flex shrink-0 items-center pl-1"><span className="mr-1.5"><Doing side={side} hidden={who.hidden} /></span>
          {over ? <IconButton label={locked ? "Another run is at work" : "Run again"} size="sm" disabled={locked} onClick={() => onAgain(who.place, round)}><IconReload /></IconButton> : <IconButton label="Stop" size="sm" onClick={() => onStop(who.place, round)}><IconPlayerStopFilled /></IconButton>}
          <IconButton label={kind === "text" ? "Copy text" : "Copy code"} size="sm" disabled={!has} onClick={() => void copy(kind === "text" ? side.text : codeOf(side.text, kind, !over) || side.text)}><IconCopy /></IconButton>
          <IconButton label="Open large" size="sm" disabled={!has} onClick={() => onLarge(who.place, round)}><IconArrowsMaximize /></IconButton>
        </span>
      </header>
      {who.hidden || !side.thinking ? null : <Thinking side={side} />}
      <div className="relative min-h-0 flex-1">{has ? <Output kind={kind} side={side} view={view} width={width} title={title} /> : <Before side={side} hidden={who.hidden} />}</div>
      {side.why && has ? <p role="status" className={cn("border-t border-line px-3 py-1.5 text-sm text-pretty", side.state === "failed" ? "text-err" : "text-fg-2")}>{who.hidden ? "It was not finished. Why is said with the names." : side.why}</p> : null}
      {who.hidden ? null : <Foot side={side} />}
    </section>
  )
})

/** Over the answers of one alias: who it is, their figures together, and what is done with all of them. */
export function Head({ kind, sides, who, locked, onStop, onAgain }: { kind: Kind; sides: Side[]; who: Who; locked: boolean; onStop(place: number): void; onAgain(place: number): void }) {
  const over = sides.every((s) => isOver(s.state))
  // read out of the replies only when it is asked for: this is drawn with every piece that comes
  const all = () => sides.map((s) => (kind === "text" ? s.text : codeOf(s.text, kind, !isOver(s.state)) || s.text).trim()).filter(Boolean).join("\n\n")
  const speed = spread(sides.map((s) => s.figures.speed)), time = spread(sides.map((s) => (isOver(s.state) ? s.figures.time : undefined))), tokens = spread(sides.map((s) => s.figures.tokens))
  const apart = (low: string, high: string) => (low === high ? null : <span className="text-fg-3"> ({low} to {high})</span>)
  return (
    <div className="flex min-w-0 flex-col hud hud-solid">
      <div className="flex h-11 items-center gap-2 pr-1.5 pl-3">
        <Name who={who} />
        <span className="ml-auto flex shrink-0 items-center pl-1">
          {over ? <IconButton label={locked ? "Another run is at work" : "Run all of them again"} size="sm" disabled={locked} onClick={() => onAgain(who.place)}><IconReload /></IconButton> : <IconButton label="Stop all of them" size="sm" onClick={() => onStop(who.place)}><IconPlayerStopFilled /></IconButton>}
          <IconButton label="Copy all of them" size="sm" disabled={!sides.some((s) => s.text.trim())} onClick={() => void copy(all())}><IconCopy /></IconButton>
        </span>
      </div>
      {who.hidden ? null : (
        <p className="num flex min-h-8 flex-wrap items-center gap-x-3.5 border-t border-line px-3 py-1 text-xs text-fg-2">
          {time || speed || tokens ? <span className="text-fg-3">Mean</span> : <span className="text-fg-3">No figures yet</span>}
          {tokens ? <span>{int(tokens.mean)} tokens{apart(int(tokens.low), int(tokens.high))}</span> : null}
          {speed ? <span>{fixed(speed.mean)} tok/s{apart(fixed(speed.low), fixed(speed.high))}</span> : null}
          {time ? <span>{duration(time.mean)}{apart(duration(time.low), duration(time.high))}</span> : null}
        </p>
      )}
    </div>
  )
}

/** Folded; its words are the model's own notes and not part of the answer. */
function Thinking({ side }: { side: Side }) {
  const now = side.state === "thinks"
  return (
    <details className="group shrink-0 border-b border-line [&[open]>.unfold]:max-h-56">
      <summary className="flex h-8 list-none items-center gap-2 px-3 text-sm text-fg-3 select-none hover:text-fg [&::-webkit-details-marker]:hidden"><span aria-hidden="true" className="transition-transform group-open:rotate-90">›</span>{now ? "Thinking" : "Thought"}{side.figures.thought ? <span className="num">{int(side.figures.thought)} tokens</span> : null}</summary>
      <div className="unfold overflow-y-auto border-t border-line"><p className="px-3 py-2 text-sm whitespace-pre-wrap text-fg-2 [overflow-wrap:anywhere]">{side.thinking.trim()}</p></div>
    </details>
  )
}

/** The place of the output before there is any. */
function Before({ side, hidden }: { side: Side; hidden: boolean }) {
  const { state } = side, failed = state === "failed"
  const said = state === "queued" ? "Its turn comes when another column is done." : state === "waits" ? "Waits for a free place in the engine." : hidden && !isOver(state) ? "It works on the answer."
    : state === "reads" ? "Reads the prompt." : state === "thinks" ? "Thinks before it answers." : state === "stopped" ? side.why ?? "Stopped before it wrote anything." : failed ? hidden ? "It failed. Why is said with the names." : side.why : ""
  return (
    <div className="grid h-full place-items-center p-6 text-center">
      <div className="w-full max-w-72">
        {isOver(state) ? null : <div aria-hidden="true" className={cn("mx-auto mb-4 grid gap-2", (state === "queued" || state === "waits") && "opacity-40")}>{[88, 100, 64].map((w) => <i key={w} className={cn("h-2 rounded-full bg-raised", state !== "queued" && state !== "waits" && "sweep")} style={{ width: `${w}%` }} />)}</div>}
        <p role={failed ? "alert" : undefined} className={cn("text-sm text-pretty", failed ? "text-err" : "text-fg-3")}>{said}</p>
        {state === "reads" && side.read !== undefined && !hidden ? <div className="mt-3"><Progress value={side.read} label="Prompt read" className="bg-read" /></div> : null}
      </div>
    </div>
  )
}

/** Quiet: they stand there for who looks for them. What it thought is told where the thinking is. */
export function Foot({ side }: { side: Side }) {
  const f = side.figures, over = isOver(side.state)
  const said = [f.tokens !== undefined && `${int(f.tokens)} tokens`, f.speed !== undefined && `${fixed(f.speed)} tok/s`, f.first !== undefined && `first word ${duration(f.first)}`].filter((x) => x !== false)
  return (
    <p className="num flex min-h-9 shrink-0 flex-wrap items-center gap-x-3.5 gap-y-0.5 border-t border-line px-3 py-2 text-xs text-fg-2">
      {said.map((x) => <span key={x.replace(/[\d.,]/g, "")}>{x}</span>)}
      <span className="text-fg-3">{over ? (f.time === undefined ? "" : `${duration(f.time)} in all`) : side.asked ? <Since at={side.asked} /> : "Not asked yet"}</span>
    </p>
  )
}
function Since({ at }: { at: number }) {
  const now = useNow(1)
  const s = Math.max(0, Math.round(now - at / 1000))
  return <>{s < 60 ? `${s} s` : duration(s)}</>
}
