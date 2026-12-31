// An answer: whose it is, what it does now, its output and its figures; and the head over all answers of one alias.
import { memo } from "react"
import { IconArrowsMaximize, IconCopy, IconPlayerStopFilled, IconReload } from "@tabler/icons-react"
import { cn } from "cn"

import { Avatar } from "@/components/avatar"
import { Badge, Status, type Tone } from "@/components/ui/badge"
import { IconButton } from "@/components/ui/button"
import { copy } from "@/features/chat/copy"
import type { Width } from "@/features/chat/live-view"
import { int } from "@/lib/format"
import { codeOf, isOver, letter, spread, type Kind, type Side, type State } from "./domain"
import { Output, type View } from "./Output"

const SAID: Record<State, { word: string; tone: Tone; live?: boolean }> = {
  waits: { word: "Waits", tone: "neutral" }, paused: { word: "Paused", tone: "warn" }, reads: { word: "Reads", tone: "read", live: true }, thinks: { word: "Thinks", tone: "ember", live: true },
  writes: { word: "Writes", tone: "ember", live: true }, done: { word: "Done", tone: "ok" }, stopped: { word: "Stopped", tone: "neutral" }, failed: { word: "Failed", tone: "err" },
}
/** Who a column is, as far as it may be said. */
export interface Who { name: string; look?: string; level: string; /** The names are hidden: `name` is a letter and nothing else tells who it is. */ hidden: boolean; place: number }

/** What it does now. With the names hidden, reading and thinking are not told apart: an alias that never thinks would show itself. */
export function Doing({ side, hidden }: { side: Side; hidden: boolean }) {
  const s = SAID[side.state], shy = hidden && !isOver(side.state) && side.state !== "paused" && side.state !== "waits"
  return <Status tone={shy ? "ember" : s.tone} live={s.live} className="text-sm text-fg-2">{shy ? "At work" : s.word}</Status>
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

const HELD = { hand: "Paused by you. It goes on from here.", request: "Stands still while a request has its place. It goes on from here." }
const ANEW = { restart: "the server was restarted.", dropped: "it stood still too long, or the model was changed.", skipped: "another comparison went first." }

export const Column = memo(function Column({ kind, side, who, round, scale, bare = false, view, width, onStop, onAgain, onLarge }: {
  kind: Kind; side: Side; who: Who; round: number; /** Tokens of the longest answer. */ scale: number; /** The head over it says whose it is. */ bare?: boolean; view: View; width: Width; onStop(place: number, round: number): void; onAgain(place: number, round: number): void; onLarge(place: number, round: number): void
}) {
  const over = isOver(side.state), has = !!side.text.trim()
  const title = `Output ${letter(who.place)}${round ? `, answer ${round + 1}` : ""}`, name = who.hidden ? `Alias ${who.name}` : `${who.name}${who.level ? `, ${who.level}` : ""}`
  return (
    <section aria-label={bare ? `${name}, answer ${round + 1}` : name} className="arrive relative flex h-full min-h-0 min-w-0 flex-col hud hud-solid">
      <header className={cn("flex shrink-0 items-center gap-2 border-b border-line pr-1.5 pl-3", bare ? "h-10" : "h-12")}>
        {bare ? <span className="num font-semibold text-fg-2">{round + 1}</span> : <Name who={who} />}
        <span className="ml-auto flex shrink-0 items-center pl-1"><span className="mr-1.5"><Doing side={side} hidden={who.hidden} /></span>
          {over ? <IconButton label="Run again" size="sm" onClick={() => onAgain(who.place, round)}><IconReload /></IconButton> : <IconButton label="Stop" size="sm" onClick={() => onStop(who.place, round)}><IconPlayerStopFilled /></IconButton>}
          <IconButton label={kind === "text" ? "Copy text" : "Copy code"} size="sm" disabled={!has} onClick={() => void copy(kind === "text" ? side.text : codeOf(side.text, kind, !over) || side.text)}><IconCopy /></IconButton>
          <IconButton label="Open large" size="sm" disabled={!has} onClick={() => onLarge(who.place, round)}><IconArrowsMaximize /></IconButton>
        </span>
      </header>
      {who.hidden || !side.thinking ? null : <Thinking side={side} />}
      <div className="relative min-h-0 flex-1">{has ? <Output kind={kind} side={side} view={view} width={width} title={title} /> : <Before side={side} hidden={who.hidden} />}</div>
      {side.why && has ? <p role="status" className={cn("border-t border-line px-3 py-1.5 text-sm text-pretty", side.state === "failed" ? "text-err" : side.cut ? "text-warn" : "text-fg-2")}>{who.hidden ? "It was not finished. Why is said with the names." : side.why}</p> : null}
      {side.held && has ? <p role="status" className="border-t border-line px-3 py-1.5 text-sm text-fg-2">{HELD[side.held]}</p> : null}
      {side.anew ? <p className="border-t border-line px-3 py-1.5 text-sm text-pretty text-fg-3">Asked again from its start: {ANEW[side.anew]}</p> : null}
      {side.changed && !who.hidden ? <p className="border-t border-line px-3 py-1.5 text-sm text-pretty text-fg-3">Changed on the alias after this was added: {side.changed.join(", ").replaceAll("_", " ")}.</p> : null}
      {who.hidden ? null : <Foot side={side} scale={scale} />}
    </section>
  )
})

/** Over the answers of one alias: who it is, their figures together, and what is done with all of them. */
export function Head({ kind, sides, who, scale, onStop, onAgain }: { kind: Kind; sides: Side[]; who: Who; scale: number; onStop(place: number): void; onAgain(place: number): void }) {
  const over = sides.every((s) => isOver(s.state))
  // read out of the replies only when it is asked for: this is drawn with every piece that comes
  const all = () => sides.map((s) => (kind === "text" ? s.text : codeOf(s.text, kind, !isOver(s.state)) || s.text).trim()).filter(Boolean).join("\n\n")
  const tokens = spread(sides.map((s) => s.figures.tokens)), thought = spread(sides.map((s) => s.figures.thought)), answer = spread(sides.map((s) => s.figures.answer)), counted = sides.filter((s) => s.figures.tokens !== undefined).length, cut = sides.filter((s) => s.cut).length
  return (
    <div className="flex min-w-0 flex-col hud hud-solid">
      <div className="flex h-11 items-center gap-2 pr-1.5 pl-3">
        <Name who={who} />
        <span className="ml-auto flex shrink-0 items-center pl-1">
          {over ? <IconButton label="Run all of them again" size="sm" onClick={() => onAgain(who.place)}><IconReload /></IconButton> : <IconButton label="Stop all of them" size="sm" onClick={() => onStop(who.place)}><IconPlayerStopFilled /></IconButton>}
          <IconButton label="Copy all of them" size="sm" disabled={!sides.some((s) => s.text.trim())} onClick={() => void copy(all())}><IconCopy /></IconButton>
        </span>
      </div>
      {who.hidden ? null : (
        <div className="border-t border-line px-3 pt-2 pb-1.5">
          <Bar scale={scale} thought={thought?.mean} tokens={tokens?.mean} />
          <p className="num mt-1.5 flex flex-wrap items-center gap-x-3.5 gap-y-0.5 text-xs text-fg-2">
            {tokens ? <><span className="font-medium text-fg">{sides.length > 1 ? "mean " : ""}{int(tokens.mean)} tokens{tokens.low === tokens.high ? null : <span className="font-normal text-fg-3"> ({int(tokens.low)} to {int(tokens.high)})</span>}</span><Split thought={thought?.mean} answer={answer?.mean} /></> : <span className="text-fg-3">{over ? "No token counts" : "Tokens are counted at the end"}</span>}
            {tokens && counted < sides.length ? <span className="text-fg-3">of {counted} of {sides.length} answers</span> : null}{cut ? <span className="text-warn">{cut} cut at the limit</span> : null}
          </p>
        </div>
      )}
    </div>
  )
}

/** Folded; its words are the model's own notes and not part of the answer. */
function Thinking({ side }: { side: Side }) {
  const now = side.state === "thinks"
  return (
    <details className="group shrink-0 border-b border-line [&[open]>.unfold]:max-h-56">
      <summary className="flex h-8 list-none items-center gap-2 px-3 text-sm text-fg-3 select-none hover:text-fg [&::-webkit-details-marker]:hidden"><span aria-hidden="true" className="transition-transform group-open:rotate-90">›</span>{now ? "Thinking" : "Thought"}</summary>
      <div className="unfold overflow-y-auto border-t border-line"><p className="px-3 py-2 text-sm whitespace-pre-wrap text-fg-2 [overflow-wrap:anywhere]">{side.thinking.trim()}</p></div>
    </details>
  )
}

/** The place of the output before there is any. */
function Before({ side, hidden }: { side: Side; hidden: boolean }) {
  const { state } = side, failed = state === "failed"
  const said = state === "waits" ? "Not asked yet." : side.held ? HELD[side.held] : hidden && !isOver(state) ? "It works on the answer."
    : state === "reads" ? "Reads the prompt." : state === "thinks" ? "Thinks before it answers." : state === "stopped" ? side.why ?? "Stopped before it wrote anything." : failed ? hidden ? "It failed. Why is said with the names." : side.why : ""
  return (
    <div className="grid h-full place-items-center p-6 text-center">
      <div className="w-full max-w-72">
        {isOver(state) ? null : <div aria-hidden="true" className={cn("mx-auto mb-4 grid gap-2", (state === "paused" || state === "waits") && "opacity-40")}>{[88, 100, 64].map((w) => <i key={w} className={cn("h-2 rounded-full bg-raised", state !== "paused" && state !== "waits" && "sweep")} style={{ width: `${w}%` }} />)}</div>}
        <p role={failed ? "alert" : undefined} className={cn("text-sm text-pretty", failed ? "text-err" : "text-fg-3")}>{said}</p>
      </div>
    </div>
  )
}

/** How long it is beside the longest of all, and how much of that was thinking. The numbers stand with it. */
function Bar({ tokens = 0, thought = 0, scale }: { tokens?: number; thought?: number; scale: number }) {
  return <div aria-hidden="true" className="flex h-1 overflow-hidden rounded-full bg-raised"><i className="h-full bg-ember transition-[width] duration-300" style={{ width: `${(thought / scale) * 100}%` }} /><i className="h-full bg-fg-2 transition-[width] duration-300" style={{ width: `${(Math.max(0, tokens - thought) / scale) * 100}%` }} /></div>
}
const Split = ({ thought, answer }: { thought?: number; answer?: number }) => (
  <>
    {thought === undefined ? null : <span className="flex items-center gap-1.5"><i aria-hidden="true" className="size-1.5 rounded-full bg-ember" />{int(thought)} thinking</span>}
    {answer === undefined ? null : <span className="flex items-center gap-1.5"><i aria-hidden="true" className="size-1.5 rounded-full bg-fg-2" />{int(answer)} answer</span>}
  </>
)
export function Foot({ side, scale }: { side: Side; scale: number }) {
  const f = side.figures
  return (
    <div className="shrink-0 border-t border-line px-3 pt-2 pb-1.5" title={f.prompt === undefined ? undefined : `The prompt with the alias's instructions: ${int(f.prompt)} tokens`}>
      <Bar tokens={f.tokens} thought={f.thought} scale={scale} />
      <p className="num mt-1.5 flex flex-wrap items-center gap-x-3.5 gap-y-0.5 text-xs text-fg-2">
        {f.tokens === undefined ? <span className="text-fg-3">{isOver(side.state) ? "Tokens not known" : "Tokens are counted at the end"}</span> : <><span className="font-medium text-fg">{int(f.tokens)} tokens</span><Split thought={f.thought} answer={f.answer} /></>}
      </p>
    </div>
  )
}
