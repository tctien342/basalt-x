import { cn } from "cn"

import { Field, Switch } from "@/components/ui/fields"
import { Segmented } from "@/components/ui/segmented"
import { Select } from "@/components/ui/select"
import { COUNT_COLUMNS, COUNT_FIGURES, COUNT_NOTES, ofPack, RUN, withShort } from "./measured"
import { keepBounds, modeRow, type ExpertModeRow, type MissedQ2, type Prior } from "./domain"

/** Under which name a list or a pair of bounds was measured. */
export const modeFigure = (id: string) => (id === "auto-128-512" ? "auto" : id === "code" ? "list-code" : "list")

const STEPS = Array.from({ length: 13 }, (_, i) => 128 + 32 * i)

/** Which experts an alias's router picks among: the whole model, a list the server has, or its own choice for each message. */
export function ExpertMode({ modes, pack, value, onChange, readsAll, onReadsAll }: { modes: ExpertModeRow[]; pack?: string; value: string; onChange(id: string): void; readsAll: boolean; onReadsAll(on: boolean): void }) {
  const now = modeRow(modes, value), total = now?.of ?? 0, bounds = keepBounds(value)
  const amount = (n: number) => ({ value: String(n), title: String(n), about: n === 512 ? "All of them" : `${Math.round(n / 5.12)}% of a layer` })
  return (
    <div className="grid gap-4 sm:grid-cols-2">
      <Field label="Experts" className="sm:col-span-2" hint={now
        ? `${now.about}${total && !bounds ? ` ${Math.round((100 * now.kept) / total)}% of the experts, so more of them are on the cards.` : ""}`
        : value === "full" ? "All of them. A smaller set is a better fit for the cards, but knows less outside its field." : "This list is no longer on the server: requests to the alias fail until another is picked."}>
        {(c) => (
          <Select {...c} className="w-full" value={now?.id ?? value} onChange={onChange} options={[
            { value: "full", title: "Full model", about: "All experts: knows the most." },
            ...modes.map((m) => ({ value: m.id, title: m.name, about: withShort(modeFigure(m.id), pack, m.about), group: m.id.startsWith("auto-") ? "Chosen for each message" : "Fixed lists" })),
            ...(!now && value !== "full" ? [{ value, title: `${value} (gone)`, about: "No longer on the server." }] : []),
          ]} />
        )}
      </Field>
      {value !== "full" && !value.startsWith("auto-") ? (
        <label className="flex items-start gap-3 sm:col-span-2">
          <Switch label="Read the prompt with all experts" checked={readsAll} onCheckedChange={onReadsAll} />
          <span>Read the prompt with all experts<span className="block text-sm text-fg-3">The list then holds only for the answer. Prompts are read as fully, and as slowly, as by the full model.</span></span>
        </label>
      ) : null}
      {bounds ? <>
        <Field label="At least" hint="Under 192, answers in a language other than the prompt's suffer first.">
          {(c) => <Select {...c} className="w-full" value={String(bounds[0])} onChange={(n) => onChange(`auto-${n}-${bounds[1]}`)} options={STEPS.filter((n) => n < bounds[1]).map(amount)} />}
        </Field>
        <Field label="At most" hint="How far it may go when the answer asks for more experts.">
          {(c) => <Select {...c} className="w-full" value={String(bounds[1])} onChange={(n) => onChange(`auto-${bounds[0]}-${n}`)} options={STEPS.filter((n) => n > bounds[0]).map(amount)} />}
        </Field>
      </> : null}
    </div>
  )
}

/** How many experts a word uses (`adaptive_k`; serve/expert_modes.py). 0: the model's own ten, always. */
export type ExpertCount = number | "fast" | "faster"
export const expertCount = (v: unknown): ExpertCount => (v === "fast" || v === "faster" ? v : Number(v ?? 0))
/** The fewest for a sure word and the most for one that spreads. */
export const countRange = (v: ExpertCount): [number, number] => (v === "fast" ? [2, 10] : v === "faster" ? [1, 10] : v ? [7, v] : [10, 10])

type Kind = keyof typeof COUNT_FIGURES
/** What each gave: `COUNT_FIGURES`. */
const COUNTS: { id: Kind; name: string; range: string; about: string }[] = [
  { id: "ten", name: "Always ten", range: "10", about: "The full model." },
  { id: "needed", name: "As needed", range: "7 to 16", about: "Closest to the full model, but no faster. A word that spreads over many may use more than ten." },
  { id: "fast", name: "Fast", range: "2 to 10", about: "A little faster in code and with several chats, for a small loss. In prose no gain was found." },
  { id: "faster", name: "Faster", range: "1 to 10", about: "For drafts of code. Not for prose, facts or anything exact." },
]
/** The columns in full, for a phone, where no heading stands above them. */
const ALONE = ["Speed, code", "Speed, prose", "Speed, 4 chats", "Same next word"]
const ROW = "@2xl:grid @2xl:grid-cols-[minmax(0,1fr)_3.75rem_3.75rem_3.75rem_4.75rem] @2xl:gap-x-2"

/** One choice of four, each with what it was measured to give and to cost. */
export function AdaptiveK({ value, pack, onChange }: { value: ExpertCount; /** The pack in use: figures of another are not shown. */ pack?: string; onChange(k: ExpertCount): void }) {
  const kind: Kind = typeof value === "string" ? value : value ? "needed" : "ten"
  const known = ofPack(pack), columns = known ? ROW : ""        // the figures are of one pack: with another there are none to show
  const pick = (k: Kind) => onChange(k === "ten" ? 0 : k === "needed" ? 16 : k)
  return (
    <fieldset className="grid min-w-0 gap-4">
      <legend className="mb-2 font-medium">Experts for each word</legend>
      <div className="num @container text-sm">
        {known ? <div aria-hidden="true" className={cn("hidden items-end border-b border-line px-2 pb-1.5 text-fg-3 *:text-right", ROW)}>
          <span className="col-span-3 col-start-2 row-start-1 pb-1">Writing speed</span><span className="col-start-5 row-start-1 pb-1">Same next</span>
          <span className="col-start-1 row-start-2 text-left!">Experts in each layer</span>
          {COUNT_COLUMNS.map((c) => <span key={c} className="row-start-2">{c}</span>)}
        </div> : null}
        <div className="divide-y divide-line">
          {COUNTS.map((row) => (row.id === "needed" && kind === "needed" ? { ...row, range: `7 to ${value}` } : row)).map((c) => (
            <label key={c.id} className={cn("block cursor-pointer items-center px-2 py-2.5 transition-colors hover:bg-raised", columns, kind === c.id && "bg-raised")}>
              <span className="flex items-start gap-3">
                <input type="radio" name="expert-count" aria-label={`${c.name}, ${c.range} experts`} checked={kind === c.id} onChange={() => pick(c.id)} className="mt-0.5 size-4 shrink-0 accent-(--fg)" />
                <span className="min-w-0"><span className="block text-base font-medium">{c.name} <span className="font-normal text-fg-2">({c.range})</span></span><span className="block text-pretty text-fg-3">{c.about}</span></span>
              </span>
              {known ? <span className="mt-2 grid grid-cols-2 gap-x-4 gap-y-1 pl-7 @2xl:contents">
                {COUNT_FIGURES[c.id].map((f, i) => (
                  <span key={i} className={cn("flex items-baseline justify-between gap-2 @2xl:block @2xl:text-right", f === null || c.id === "ten" ? "text-fg-3" : "text-fg")}>
                    <span className="text-fg-3 @2xl:sr-only">{ALONE[i]}</span> <span className="whitespace-nowrap">{f ?? "–"}</span>
                  </span>
                ))}
              </span> : null}
            </label>
          ))}
        </div>
      </div>
      {kind === "needed" ? (
        <Field label="At most" className="sm:max-w-1/2" hint={`In the last third of the layers, for words that spread over many experts. Elsewhere it is 10.${known ? " The figures above are for 16." : ""}`}>
          {(c) => <Select {...c} className="w-full" value={String(value)} onChange={(n) => onChange(Number(n))} options={[16, 15, 14, 13, 12, 11, 10].map((n) => ({
            value: String(n), title: `${n} experts`, about: n === 16 ? "As max thinking does" : n === 10 ? "Never more than usual" : undefined,
          }))} />}
        </Field>
      ) : null}
      <details className="text-sm text-fg-3">
        <summary className="w-fit cursor-pointer rounded-sm text-fg-2 hover:text-fg">{known ? "How this was measured" : `Not measured on this pack, only on ${RUN.pack}`}</summary>
        <ul className="mt-2 grid list-disc gap-1 pl-5 text-pretty">{COUNT_NOTES.map((t) => <li key={t}>{t}</li>)}</ul>
      </details>
    </fieldset>
  )
}

/** Q2 for missed experts: which tokens may use the 2-bit copy of one that no card holds. `there`: the engine has the copies. */
export function MissedExperts({ value, pack, there, onChange }: { value: MissedQ2; pack?: string; there: boolean; onChange(v: MissedQ2): void }) {
  return (
    <Field label="2-bit copies while writing" hint={there ? "For requests that do not say." : "The engine was started without 2-bit copies, so every expert is computed in full."}>
      {(c) => <Select {...c} className="w-full" disabled={!there} value={value} onChange={(v) => onChange(v as MissedQ2)} options={[
        { value: "off", title: "Off", about: "Every expert is computed as the model pack stores it." },
        { value: "drafts", title: "Drafted tokens only", about: withShort("copies-drafts", pack, "Guessed tokens may use the 2-bit copy of an expert that weighs little. The certain token never does.") },
        { value: "all", title: "All tokens", about: withShort("copies-all", pack, "Every token may. The furthest from the full model.") },
      ]} />}
    </Field>
  )
}

/** How far an expert on a card is preferred to one of nearly the same weight that the CPU would compute (`expert_prior`). */
export function ExpertPrior({ value, pack, onChange }: { value: Prior; pack?: string; onChange(v: Prior): void }) {
  return (
    <Field label="Prefer experts on the cards" hint="For requests that do not say.">
      {(c) => <Select {...c} className="w-full" value={value} onChange={(v) => onChange(v as Prior)} options={[
        { value: "off", title: "Off", about: "Every word gets the ten experts that weigh most, wherever they lie." },
        { value: "light", title: "Light", about: withShort("prior-light", pack, "An expert on a card steps in for one that weighs up to 1.3 times as much.") },
        { value: "medium", title: "Medium", about: withShort("prior-medium", pack, "For one that weighs up to 1.6 times as much.") },
        { value: "strong", title: "Strong", about: withShort("prior-strong", pack, "For one that weighs up to 2.7 times as much. The furthest from the full model.") },
      ]} />}
    </Field>
  )
}

/** How often the layers run that the model's file holds `made` times (`layer_runs`). All of them is not stored. */
export function LayerRuns({ value, made, onChange }: { value: number; made: number; onChange(runs: number): void }) {
  return (
    <div className="grid justify-items-start gap-1.5">
      <span>Passes of the model's loop</span>
      <Segmented label="Passes of the model's loop" value={String(Math.min(value, made))} onChange={(v) => onChange(Number(v))}
        options={Array.from({ length: made }, (_, i) => ({ value: String(i + 1), label: i ? `${i + 1} passes` : "1 pass" }))} />
      <span className="text-sm text-pretty text-fg-3">The model was made with {made}, the most it can do. For prompt and reply, and for requests that do not say. A running chat is read again once after a change.</span>
    </div>
  )
}

/** How new prompt parts under about 6,000 tokens are read. `there`: the engine has the 2-bit copies. */
export function PromptMode({ performance, pack, there, onChange }: { performance: boolean; pack?: string; there: boolean; onChange(performance: boolean): void }) {
  return (
    <Field label="2-bit copies while reading a prompt" hint={there ? "For requests that do not say." : "The engine was started without 2-bit copies, so every prompt is read in full quality."}>
      {(c) => <Select {...c} className="w-full" disabled={!there} value={performance ? "performance" : "quality"} onChange={(v) => onChange(v === "performance")} options={[
        { value: "quality", title: "Off (quality)", about: "Every expert is computed as the model pack stores it." },
        { value: "performance", title: "On (performance)", about: withShort("copies-prompt", pack, "New parts under about 6,000 tokens are read with the copies, longer ones without.") },
      ]} />}
    </Field>
  )
}
