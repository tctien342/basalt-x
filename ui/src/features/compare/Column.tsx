// An answer: whose it is, what it does now, its output and its figures; and the head over all answers of one alias.
import { memo, useState } from "react"
import { IconArrowsMaximize, IconCopy, IconDownload, IconPlayerStopFilled, IconReload } from "@tabler/icons-react"
import { cn } from "cn"

import { Avatar } from "@/components/avatar"
import { Pop } from "@/features/chat/send-while"
import { Badge, Status, type Tone } from "@/components/ui/badge"
import { Button, IconButton } from "@/components/ui/button"
import { copy, download } from "@/features/chat/copy"
import type { Width } from "@/features/chat/live-page"
import { baseOf, modelLooks, type Model } from "@/features/chat/store"
import { lookOf, looksWith } from "@/lib/avatar"
import { aliasName, int } from "@/lib/format"
import { apartBy, atTry, codeOf, fileOf, interruptedSaid, isOver, letter, levelName, placesSaid, rateSaid, spread, tallyOf, verdictOf, withFile, writerOf, type Kind, type Run, type Side, type Speeds, type State } from "./domain"
import { Grip } from "./arrange"
import { Mend } from "./Mend"
import { Output, type View } from "./Output"
import type { Fault } from "./wire"

const SAID: Record<State, { word: string; tone: Tone; live?: boolean }> = {
  waits: { word: "Waits", tone: "neutral" }, paused: { word: "Paused", tone: "warn" }, reads: { word: "Reads", tone: "read", live: true }, thinks: { word: "Thinks", tone: "ember", live: true },
  writes: { word: "Writes", tone: "ember", live: true }, checks: { word: "Checking", tone: "read", live: true }, done: { word: "Done", tone: "ok" }, stopped: { word: "Stopped", tone: "neutral" }, failed: { word: "Failed", tone: "err" },
}
/** Who a column is, as far as it may be said. */
export interface Who { name: string; look?: string; level: string; /** The names are hidden: `name` is a letter and nothing else tells who it is. */ hidden: boolean; place: number; /** The model or pack that wrote it, where the columns differ in that. */ on?: string }

/** Who the columns are, from left to right. `from`: the letters begin behind so many others, where several comparisons stand together. */
export function whosOf(run: Run, models: readonly Model[], from = 0): Who[] {
  const looks = looksWith(modelLooks(models), run.columns.map((c) => c.model)), base = baseOf(models), on = apartBy(run.columns.map((_, i) => writerOf(run, i)))
  return run.order.map((at, place) => { const c = run.columns[at]; return run.hidden ? { name: letter(from + place), level: "", hidden: true, place } : { name: aliasName(c.model, base), look: c.avatar || lookOf(looks, c.model), level: c.effort ? levelName(c.effort) : "", hidden: false, place, on: on[at] || undefined } })
}

/** What is said beside a name where one alias stands more than once: how much it thinks. "" for all others. */
export const levelBeside = (who: Who, all: readonly Who[]): string => (!who.hidden && all.filter((w) => w.name === who.name).length > 1 ? who.level || "Usual" : "")

/** What it does now. With the names hidden, reading and thinking are not told apart: an alias that never thinks would show itself. */
export function Doing({ side, hidden, retries }: { side: Side; hidden: boolean; retries: number }) {
  const s = SAID[side.state], shy = hidden && !isOver(side.state) && side.state !== "paused" && side.state !== "waits" && side.state !== "checks"
  if (side.held === "limit") return <Status tone="warn" className="text-sm text-fg-2">Rests</Status>
  // said with the names hidden too: it is what the check found, and tells of no alias
  if (side.earlier.length && !isOver(side.state) && side.state !== "paused" && side.state !== "checks") return <Status tone="warn" live className="num text-sm text-fg-2">Mending, {side.earlier.length} of {side.retries ?? retries}</Status>
  return <Status tone={shy ? "ember" : s.tone} live={s.live} className="text-sm text-fg-2">{shy ? "At work" : s.word}</Status>
}
export function Name({ who, size = 26 }: { who: Who; size?: number }) {
  return (
    // The level gives way first: with no room beside the name it falls into a second line, which is not seen.
    <span className="flex min-w-0 flex-wrap items-center gap-2 overflow-hidden" style={{ height: size }}>
      {who.hidden ? <span aria-hidden="true" className="grid shrink-0 place-items-center rounded-full bg-raised font-semibold" style={{ width: size, height: size }}>{who.name}</span> : <Avatar look={who.look} size={size} />}
      <span className="truncate font-semibold" style={{ maxWidth: `calc(100% - ${size + 8}px)` }} title={who.level && !who.hidden ? `${who.name}, ${who.level}` : who.name}>{who.hidden ? `Alias ${who.name}` : who.name}</span>
      {who.level && !who.hidden ? <Badge>{who.level}</Badge> : null}
    </span>
  )
}

export const nameOf = (who: Who) => (who.hidden ? `Alias ${who.name}` : `${who.name}${who.level ? `, ${who.level}` : ""}`)
/** Said only where the columns differ in it: speeds and words of different models are not to be taken for those of one. */
export const WrittenBy = ({ who }: { who: Who }) => (who.on ? <p className="truncate border-t border-line px-3 py-1.5 text-sm text-fg-2" title={who.on}>Written by {who.on}</p> : null)

const HELD = { hand: "Paused by you. It goes on from here.", request: "Stands still while a request has its place. It goes on from here.", busy: "Waits until the engine is free. It goes on from here.", limit: "Rests to keep to the limit beside other requests. It goes on by itself." }
const ANEW = { restart: "the server was restarted.", dropped: "it stood still too long, or the model was changed.", skipped: "another comparison went first." }

/** Hands over the file of an answer as it is looked at. With the names hidden its name has the letter only. */
export function save(side: Side, kind: Kind, title: string, who: Who, round: number) { const f = fileOf(side, kind, title, who.name, round); if (f) download(f.name, f.text, f.type) }

export const Column = memo(function Column({ kind, title: of, side, who, round, retries, scale, speeds, bare = false, view, width, onStop, onAgain, onMend, onLarge }: {
  kind: Kind; /** Of the comparison. */ title: string; side: Side; who: Who; round: number; /** How many it may have. */ retries: number; /** Tokens of the longest answer. */ scale: number; /** Its speed is measured: that of all answers of its alias; null while there is none. */ speeds?: Speeds | null; /** The head over it says whose it is. */ bare?: boolean; view: View; width: Width; onStop(place: number, round: number): void; onAgain(place: number, round: number): void; onMend(place: number, round: number, said: string): Promise<void>; onLarge(place: number, round: number): void
}) {
  const over = isOver(side.state), has = !!side.text.trim() || side.earlier.length > 0, [look, setLook] = useState<number | null>(null), at = Math.min(look ?? side.earlier.length, side.earlier.length), shown = atTry(side, at)
  const title = `Output ${letter(who.place)}${round ? `, answer ${round + 1}` : ""}`, name = nameOf(who)
  return (
    <section aria-label={bare ? `${name}, answer ${round + 1}` : name} className="arrive relative flex h-full min-h-0 min-w-0 flex-col hud hud-solid">
      <header data-handle={bare ? undefined : ""} className={cn("flex shrink-0 items-center gap-2 border-b border-line pr-1.5 pl-3", bare ? "h-10" : "h-12 md:cursor-grab md:select-none md:active:cursor-grabbing")}>
        {/* on a phone one column fills the screen: there the tabs over it are dragged */}
        {bare ? <span className="num font-semibold text-fg-2">{round + 1}</span> : <><Grip name={name} className="max-md:hidden" /><Name who={who} /></>}
        <span className="ml-auto flex shrink-0 items-center pl-1"><span className="mr-1.5"><Doing side={side} hidden={who.hidden} retries={retries} /></span>
          {over ? <IconButton label="Run again" size="sm" onClick={() => onAgain(who.place, round)}><IconReload /></IconButton> : <IconButton label="Stop" size="sm" onClick={() => onStop(who.place, round)}><IconPlayerStopFilled /></IconButton>}
          <IconButton label={kind === "text" ? "Copy text" : "Copy code"} size="sm" disabled={!has} onClick={() => void copy(kind === "text" ? side.text : codeOf(withFile(shown).text, kind, !over) || shown.text)}><IconCopy /></IconButton>
          <IconButton label="Download" size="sm" disabled={!withFile(shown).text.trim()} onClick={() => save(shown, kind, of, who, round)}><IconDownload /></IconButton>
          <IconButton label="Open large" size="sm" disabled={!has} onClick={() => onLarge(who.place, round)}><IconArrowsMaximize /></IconButton>
        </span>
      </header>
      {who.hidden || !shown.thinking ? null : <Thinking side={shown} />}
      <div data-still className="relative min-h-0 flex-1">{has ? <Output kind={kind} side={shown} view={view} width={width} title={title} /> : <Before side={side} hidden={who.hidden} />}</div>
      {kind === "text" ? null : <Verdict side={side} at={at} onAt={(k) => setLook(k === side.earlier.length ? null : k)} kind={kind} hidden={who.hidden} onMend={(said) => onMend(who.place, round, said)} />}
      {side.why && has && !side.faulty ? <p role="status" className={cn("border-t border-line px-3 py-1.5 text-sm text-pretty", side.state === "failed" ? "text-err" : side.cut ? "text-warn" : "text-fg-2")}>{who.hidden ? "It was not finished. Why is said with the names." : side.why}</p> : null}
      {side.held && has && (side.state === "paused" || side.held === "limit") ? <p role="status" className="border-t border-line px-3 py-1.5 text-sm text-fg-2">{HELD[side.held]}</p> : null}
      {side.anew ? <p className="border-t border-line px-3 py-1.5 text-sm text-pretty text-fg-3">Asked again from its start: {ANEW[side.anew]}</p> : null}
      {side.changed && !who.hidden ? <p className="border-t border-line px-3 py-1.5 text-sm text-pretty text-fg-3">Changed on the alias after this was added: {side.changed.join(", ").replaceAll("_", " ")}.</p> : null}
      {bare ? null : <WrittenBy who={who} />}
      {who.hidden ? null : <Foot side={side} scale={scale} speeds={speeds} bare={bare} />}
    </section>
  )
})

const FAULTS: Record<Fault["kind"], string> = { none: "There is nothing to show in the answer", cut: "It stops before its end", form: "It is not well formed", script: "A script fails", outside: "It asks for something from outside", empty: "Nothing is to be seen", endless: "It never comes to rest" }
const TONE = { once: "ok", mended: "warn", partly: "neutral", faulty: "err" } as const
/** What the check of a page or drawing found, and its tries to look at. Facts only: whether it is good is for the reader to say. */
export function Verdict({ side, at, onAt, kind, hidden, onMend }: { side: Side; at: number; onAt(k: number): void; kind: Kind; hidden: boolean; onMend(said: string): Promise<void> }) {
  const verdict = verdictOf(side), n = side.earlier.length, { check, by, places, leftOut, said } = atTry(side, at), faults = check?.errors ?? [], notes = check?.notes ?? [], count = (n: number, word: string) => `${n} ${word}${n === 1 ? "" : "s"}`
  if (!verdict && !n && !(isOver(side.state) && side.text.trim())) return null
  return (
    <div className="flex min-h-9 flex-wrap items-center gap-x-2.5 gap-y-1 border-t border-line py-1 pr-1.5 pl-3 text-sm">
      {verdict ? <Status tone={TONE[verdict.end]} className="font-medium">{verdict.said}</Status> : n ? <span className="text-fg-3">{side.said ? "Mended by hand" : "The try before was faulty"}</span> : null}
      {verdict?.because ? <span className="text-fg-2">It {verdict.because}</span> : null}
      {check && !check.browser ? <span className="text-fg-3">Not checked in a browser</span> : null}
      {places ? <span className="num text-fg-3">{placesSaid(places, leftOut)}</span> : by === "file" && check ? <span className="text-fg-3">Written again in full</span> : null}
      <span className="ml-auto flex items-center gap-1.5">
        {at === n ? <Mend key={n} side={side} kind={kind} hidden={hidden} onMend={onMend} /> : null}
        {said ? <Pop className="max-h-96 w-96 overflow-y-auto p-3.5 text-sm" trigger={<Button size="sm" variant="ghost">What was said</Button>}><p className="font-medium">What its alias was told</p><p className="mt-1.5 font-mono text-xs whitespace-pre-wrap text-fg-2 [overflow-wrap:anywhere]">{said}</p></Pop> : null}
        {faults.length || notes.length ? (
          <Pop className="max-h-96 w-96 overflow-y-auto p-3.5" trigger={<Button size="sm" variant="ghost" className={cn(faults.length && "text-err")}>{faults.length ? count(faults.length, "error") : count(notes.length, "note")}</Button>}>
            {faults.length ? <p className="font-medium">What was wrong{n ? ` with try ${at + 1}` : ""}</p> : null}
            <ul className="mt-2 grid gap-3 empty:hidden">
              {faults.map((f, i) => (
                <li key={i} className="text-sm"><p>{FAULTS[f.kind] ?? "It is faulty"}{f.line === null ? "" : `, line ${f.line}`}.</p>
                  <p className="mt-0.5 font-mono text-xs text-fg-2 [overflow-wrap:anywhere]">{f.text}</p>{f.source ? <p className="mt-1 rounded-sm bg-raised px-2 py-1 font-mono text-xs text-fg-3 [overflow-wrap:anywhere]">{f.source}</p> : null}</li>
              ))}
            </ul>
            {notes.length ? <div className={cn("text-sm", faults.length && "mt-3.5 border-t border-line pt-3")}><p className="font-medium">Seen, but no fault</p>{notes.map((t, i) => <p key={i} className="mt-1 text-fg-2 first-letter:uppercase [overflow-wrap:anywhere]">{t}</p>)}</div> : null}
          </Pop>
        ) : null}
        {n ? <span role="group" aria-label="Tries" className="flex items-center gap-0.5"><span className="mr-1 text-fg-3">Try</span>{[...side.earlier, side].map((_, k) => <button key={k} type="button" aria-pressed={k === at} onClick={() => onAt(k)} className={cn("num grid size-6.5 place-items-center rounded-sm", k === at ? "bg-raised font-semibold" : "text-fg-3 hover:text-fg")}>{k + 1}</button>)}</span> : null}
      </span>
    </div>
  )
}

/** Over the answers of one alias: who it is, their figures together, and what is done with all of them. */
export function Head({ kind, sides, who, scale, speeds, onStop, onAgain }: { kind: Kind; sides: Side[]; who: Who; scale: number; speeds?: Speeds | null; onStop(place: number): void; onAgain(place: number): void }) {
  const over = sides.every((s) => isOver(s.state))
  // read out of the replies only when it is asked for: this is drawn with every piece that comes
  const all = () => sides.map(withFile).map((s) => (kind === "text" ? s.text : codeOf(s.text, kind, !isOver(s.state)) || s.text).trim()).filter(Boolean).join("\n\n")
  // all figures come from the same answers: one that is being mended has those of its first try, but no sum yet
  const known = sides.filter((s) => s.figures.tokens !== undefined), mean = (of: (s: Side) => number | undefined) => spread(known.map(of))
  const tokens = mean((s) => s.figures.tokens), thought = mean((s) => s.figures.thought), answer = mean((s) => s.figures.answer), more = mean((s) => s.figures.more ?? 0), sound = tallyOf(sides), cut = known.filter((s) => s.cut).length
  return (
    <div className="flex min-w-0 flex-col hud hud-solid">
      <div data-handle="" className="flex h-11 cursor-grab items-center gap-2 pr-1.5 pl-3 select-none active:cursor-grabbing">
        <Grip name={nameOf(who)} /><Name who={who} />
        <span className="ml-auto flex shrink-0 items-center pl-1">
          {over ? <IconButton label="Run all of them again" size="sm" onClick={() => onAgain(who.place)}><IconReload /></IconButton> : <IconButton label="Stop all of them" size="sm" onClick={() => onStop(who.place)}><IconPlayerStopFilled /></IconButton>}
          <IconButton label="Copy all of them" size="sm" disabled={!sides.some((s) => withFile(s).text.trim())} onClick={() => void copy(all())}><IconCopy /></IconButton>
        </span>
      </div>
      {sound ? <p className="num border-t border-line px-3 py-1.5 text-sm font-medium">{sound}</p> : null}
      <WrittenBy who={who} />
      {who.hidden ? null : (
        <div className="border-t border-line px-3 pt-2 pb-1.5">
          {speeds === undefined ? null : <p className="num mb-1.5 flex flex-wrap items-baseline gap-x-2.5"><span className="text-3xl font-semibold">{speeds?.median == null ? <span className="text-fg-3">– t/s</span> : rateSaid(speeds.median)}</span><span className="text-sm text-fg-3">{speeds?.median == null ? over ? "No speed" : "Not measured yet" : `${range(speeds)}of ${speeds.of}`}</span></p>}
          <Bar scale={scale} thought={thought?.mean} answer={answer?.mean} more={more?.mean} />
          <p className="num mt-1.5 flex flex-wrap items-center gap-x-3.5 gap-y-0.5 text-xs text-fg-2">
            {tokens ? <><span className="font-medium text-fg">{sides.length > 1 ? "mean " : ""}{int(tokens.mean)} tokens{tokens.low === tokens.high ? null : <span className="font-normal text-fg-3"> ({int(tokens.low)} to {int(tokens.high)})</span>}</span><Split thought={thought?.mean} answer={answer?.mean} more={more?.mean} /></> : <span className="text-fg-3">{over ? "No token counts" : "Tokens are counted at the end"}</span>}
            {tokens && known.length < sides.length ? <span className="text-fg-3">of {known.length} of {sides.length} answers</span> : null}{cut ? <span className="text-warn">{cut} cut at the limit</span> : null}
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
    <details className="group shrink-0 border-b border-line">
      <summary className="flex h-8 list-none items-center gap-2 px-3 text-sm text-fg-3 select-none hover:text-fg [&::-webkit-details-marker]:hidden"><span aria-hidden="true" className="transition-transform group-open:rotate-90">›</span>{now ? "Thinking" : "Thought"}</summary>
      <div className="max-h-56 overflow-y-auto border-t border-line"><p className="px-3 py-2 text-sm whitespace-pre-wrap text-fg-2 [overflow-wrap:anywhere]">{side.thinking.trim()}</p></div>
    </details>
  )
}

/** The place of the output before there is any. */
function Before({ side, hidden }: { side: Side; hidden: boolean }) {
  const { state } = side, failed = state === "failed"
  const said = state === "waits" ? side.held === "busy" ? "Waits until the engine is free." : "Not asked yet." : side.held ? HELD[side.held] : hidden && !isOver(state) ? "It works on the answer."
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

/** How long it is beside the longest of all: its thinking, its answer, and what the retries took. The numbers stand with it. */
const RETRY = "bg-[repeating-linear-gradient(115deg,var(--warn)_0_2px,transparent_2px_4px)]"
function Bar({ thought = 0, answer = 0, more = 0, scale }: { thought?: number; answer?: number; more?: number; scale: number }) {
  return <div aria-hidden="true" className="flex h-1 overflow-hidden rounded-full bg-raised">{([[thought, "bg-ember"], [answer, "bg-fg-2"], [more, RETRY]] as const).map(([v, look]) => <i key={look} className={cn("h-full transition-[width] duration-300", look)} style={{ width: `${(v / scale) * 100}%` }} />)}</div>
}
const Split = ({ thought, answer, more }: { thought?: number; answer?: number; more?: number }) => (
  <>
    {([[thought, "thinking", "bg-ember"], [answer, "answer", "bg-fg-2"], [more || undefined, "retries", RETRY]] as const).map(([v, said, look]) => (v === undefined ? null : <span key={said} className="flex items-center gap-1.5 whitespace-nowrap"><i aria-hidden="true" className={cn("size-1.5 rounded-full", look)} />{int(v)} {said}</span>))}
  </>
)
/** "median, 39.8 to 42.0, " in front of how many there are. */
const range = ({ low, high, of }: Speeds) => (of < 2 ? "" : low === high ? "median " : `median, ${low?.toFixed(1)} to ${high?.toFixed(1)}, `)
/** How fast it was written, alone at the engine; under it nothing that is not known. */
function Rate({ side, speeds, bare }: { side: Side; speeds: Speeds | null; bare: boolean }) {
  const s = side.speed, more = s ? [s.interrupted ? interruptedSaid(s.interrupted) : "", s.first === null ? "" : `first token after ${s.first.toFixed(1)} s`].filter(Boolean).join(", ") : ""
  return (
    <p className="num mb-1.5 flex flex-wrap items-baseline gap-x-2.5" title={s && s.read !== null ? `${int(s.read)} tokens of the prompt were read${s.reused === null ? "" : `, ${int(s.reused)} were still there`}.` : undefined}>
      {s?.rate != null ? <span className="text-lg font-semibold">{rateSaid(s.rate)}</span> : <span className="text-sm text-fg-3">{s ? `No speed${s.why ? `: ${s.why.charAt(0).toLowerCase()}${s.why.slice(1).replace(/\.$/, "")}` : ""}` : isOver(side.state) ? "No speed" : "Speed is known at the end"}</span>}
      {more ? <span className="text-xs text-fg-3 first-letter:uppercase">{more}</span> : null}
      {!bare && speeds?.median != null && speeds.of > 1 ? <span className="ml-auto text-xs text-fg-2">median of {speeds.of}: {rateSaid(speeds.median)}</span> : null}
    </p>
  )
}
export function Foot({ side, scale, speeds, bare = false }: { side: Side; scale: number; speeds?: Speeds | null; bare?: boolean }) {
  const f = side.figures
  return (
    <div data-foot className="shrink-0 border-t border-line px-3 pt-2 pb-1.5" title={[f.prompt !== undefined && `The prompt with the alias's instructions: ${int(f.prompt)} tokens.`, f.more && "Thinking and answer are those of the first try."].filter(Boolean).join(" ") || undefined}>
      {speeds === undefined ? null : <Rate side={side} speeds={speeds} bare={bare} />}
      <Bar thought={f.thought} answer={f.answer} more={f.more} scale={scale} />
      <p className="num mt-1.5 flex flex-wrap items-center gap-x-3.5 gap-y-0.5 text-xs text-fg-2">
        {f.tokens === undefined ? <span className="text-fg-3">{isOver(side.state) ? "Tokens not known" : "Tokens are counted at the end"}</span> : <><span className="font-medium text-fg">{int(f.tokens)} tokens</span><Split thought={f.thought} answer={f.answer} more={f.more} /></>}
      </p>
    </div>
  )
}
