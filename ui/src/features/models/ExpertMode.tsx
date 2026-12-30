import { cn } from "cn"

import { Field, Switch } from "@/components/ui/fields"
import { Select } from "@/components/ui/select"
import { keepBounds, modeRow, type ExpertModeRow, type MissedQ2 } from "./domain"

const STEPS = Array.from({ length: 13 }, (_, i) => 128 + 32 * i)

/** Which experts an alias's router picks among: the whole model, a list the server has, or its own choice for each message. */
export function ExpertMode({ modes, value, onChange, readsAll, onReadsAll }: { modes: ExpertModeRow[]; value: string; onChange(id: string): void; readsAll: boolean; onReadsAll(on: boolean): void }) {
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
            ...modes.map((m) => ({ value: m.id, title: m.name, about: m.about, group: m.id.startsWith("auto-") ? "Chosen for each message" : "Fixed lists" })),
            ...(!now && value !== "full" ? [{ value, title: `${value} (gone)`, about: "No longer on the server." }] : []),
          ]} />
        )}
      </Field>
      {value !== "full" && !value.startsWith("auto-") ? (
        <label className="flex items-start gap-3 sm:col-span-2">
          <Switch label="Read the prompt with all experts" checked={readsAll} onCheckedChange={onReadsAll} />
          <span>Read the prompt with all experts<span className="block text-sm text-fg-3">Better answers on knowledge and in languages other than English. Long prompts are read more slowly.</span></span>
        </label>
      ) : null}
      {bounds ? <>
        <Field label="At least" hint="Fewer is faster. Under 192, answers in a language other than the prompt's suffer first.">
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

type Kind = "ten" | "needed" | "fast" | "faster"
interface Count { id: Kind; name: string; range: string; about: string; /** As `COLUMNS`. */ figures: (string | null)[] }
/** Measured 30 Dec 2026 on NVFP4-DQ8, each against ten experts in the same run. "As needed" ran only in a shorter test: `COUNT_NOTES`. */
const COUNTS: Count[] = [
  { id: "ten", name: "Always ten", range: "10", about: "The full model.", figures: ["0%", "0%", "0%", "20 of 24", "100%", "100%"] },
  { id: "needed", name: "As needed", range: "7 to 16", about: "Closest to the full model, but no faster. A word that spreads over many may use more than ten.", figures: ["±0%", null, null, null, "99%", "93%"] },
  { id: "fast", name: "Fast", range: "2 to 10", about: "Faster everywhere, for a small loss.", figures: ["+13%", "+14%", "+14%", "20 of 24", "98%", "93%"] },
  { id: "faster", name: "Faster", range: "1 to 10", about: "For single code questions. Long chats gain less.", figures: ["+21%", "+23%", "+30%", "19 of 24", "95%", "84%"] },
]
const COLUMNS = ["Code", "Thinking", "4 chats", "Tasks right", "English", "Multilingual"]
/** The same six in full, for a phone, where no heading stands above them. */
const ALONE = ["Speed, code", "Speed, thinking", "Speed, 4 chats", "Code tasks right", "Same word, English", "Same word, multilingual"]
const ROW = "@2xl:grid @2xl:grid-cols-[minmax(0,1fr)_repeat(3,3.75rem)_4.75rem_3.75rem_5.25rem] @2xl:gap-x-2"

/** One choice of four, each with what it was measured to give and to cost. */
export function AdaptiveK({ value, onChange }: { value: ExpertCount; onChange(k: ExpertCount): void }) {
  const kind: Kind = typeof value === "string" ? value : value ? "needed" : "ten"
  const pick = (k: Kind) => onChange(k === "ten" ? 0 : k === "needed" ? 16 : k)
  return (
    <fieldset className="grid min-w-0 gap-4">
      <legend className="mb-2 font-medium">Experts for each word</legend>
      <div className="num @container text-sm">
        <div aria-hidden="true" className={cn("hidden items-end border-b border-line px-2 pb-1.5 text-fg-3 *:text-right", ROW)}>
          <span className="col-span-3 col-start-2 row-start-1 pb-1">Writing speed</span><span className="col-span-2 col-start-6 row-start-1 pb-1">Same next word</span>
          <span className="col-start-1 row-start-2 text-left!">Experts in each layer</span>
          {COLUMNS.map((c) => <span key={c} className="row-start-2">{c}</span>)}
        </div>
        <div className="divide-y divide-line">
          {COUNTS.map((row) => (row.id === "needed" && kind === "needed" ? { ...row, range: `7 to ${value}` } : row)).map((c) => (
            <label key={c.id} className={cn("block cursor-pointer items-center px-2 py-2.5 transition-colors hover:bg-raised", ROW, kind === c.id && "bg-raised")}>
              <span className="flex items-start gap-3">
                <input type="radio" name="expert-count" aria-label={`${c.name}, ${c.range} experts`} checked={kind === c.id} onChange={() => pick(c.id)} className="mt-0.5 size-4 shrink-0 accent-(--fg)" />
                <span className="min-w-0"><span className="block text-base font-medium">{c.name} <span className="font-normal text-fg-2">({c.range})</span></span><span className="block text-pretty text-fg-3">{c.about}</span></span>
              </span>
              <span className="mt-2 grid grid-cols-2 gap-x-4 gap-y-1 pl-7 @2xl:contents">
                {c.figures.map((f, i) => (
                  <span key={i} className={cn("flex items-baseline justify-between gap-2 @2xl:block @2xl:text-right", f === null || c.id === "ten" ? "text-fg-3" : "text-fg")}>
                    <span className="text-fg-3 @2xl:sr-only">{ALONE[i]}</span> <span className="whitespace-nowrap">{f ?? "–"}</span>
                  </span>
                ))}
              </span>
            </label>
          ))}
        </div>
      </div>
      {kind === "needed" ? (
        <Field label="At most" className="sm:max-w-1/2" hint="In the last third of the layers, for words that spread over many experts. Elsewhere it is 10. The figures above are for 10.">
          {(c) => <Select {...c} className="w-full" value={String(value)} onChange={(n) => onChange(Number(n))} options={[16, 15, 14, 13, 12, 11, 10].map((n) => ({
            value: String(n), title: `${n} experts`, about: n === 16 ? "As max thinking does" : n === 10 ? "Never more than usual" : undefined,
          }))} />}
        </Field>
      ) : null}
      <details className="text-sm text-fg-3">
        <summary className="w-fit cursor-pointer rounded-sm text-fg-2 hover:text-fg">How this was measured</summary>
        <ul className="mt-2 grid list-disc gap-1 pl-5 text-pretty">{COUNT_NOTES.map((t) => <li key={t}>{t}</li>)}</ul>
      </details>
    </fieldset>
  )
}

const COUNT_NOTES = [
  "30 Dec 2026, Flash-Next NVFP4-DQ8 on this server, without 2-bit copies. Speed is against ten experts in the same run, three passes each.",
  "Ten experts wrote 135 tokens/s of code alone, 105 with thinking, and 148 with four chats together. The gain changes with the text.",
  "These are single questions. In conversations of three turns with a tool, Faster gained only about 4%: each step took 17 to 25% less time, but fewer drafted words were accepted. Fast was not measured there.",
  "Code tasks: 12 Python tasks, each without and with thinking, run against tests. One task more or less is chance.",
  "Same next word: how often the likeliest next word is the full model's, over 80 tokens of each kind. In code it always was. Multilingual was measured on Vietnamese text only.",
  "KL divergence, the distance from the full model: Fast 0.013 (code 0.007, multilingual 0.018), Faster 0.053 (code 0.019, multilingual 0.084). Faster is rated a large change.",
  "As needed was as fast as ten in three runs of code (between 3% slower and as fast, which is chance): it still uses 9.8 to 9.9 experts on average. Same next word: a shorter test, 40 tokens of each kind. Its 8 easier code tasks were all right.",
  "With an adapter the gain is the same: with Swift, which changes every layer, Faster wrote 14% faster (give or take 4) and was as close to the full model (KL divergence 0.054). The adapter itself makes each step longer.",
  "Fewer experts than this broke the answers: with two for every word no code task was right.",
  "Prompts are always read with ten experts, max thinking uses its full number, and a reply that loops uses ten.",
]

/** Q2 for missed experts: which tokens may use the 2-bit copy of one that no card holds. `there`: the engine has the copies. */
export function MissedExperts({ value, there, onChange }: { value: MissedQ2; there: boolean; onChange(v: MissedQ2): void }) {
  return (
    <Field label="2-bit copies while writing" hint={there ? "For requests that do not say." : "The engine was started without 2-bit copies, so every expert is computed in full."}>
      {(c) => <Select {...c} className="w-full" disabled={!there} value={value} onChange={(v) => onChange(v as MissedQ2)} options={[
        { value: "off", title: "Off", about: "Every expert is computed as the model pack stores it." },
        { value: "drafts", title: "Drafted tokens only", about: "Tokens the drafter guessed may use the 2-bit copy of an expert that weighs little. The token that is certain never does." },
        { value: "all", title: "All tokens", about: "Every token may. Fastest, and the furthest from the full model." },
      ]} />}
    </Field>
  )
}

/** How new prompt parts under about 6,000 tokens are read. `there`: the engine has the 2-bit copies. */
export function PromptMode({ performance, there, onChange }: { performance: boolean; there: boolean; onChange(performance: boolean): void }) {
  return (
    <Field label="2-bit copies while reading a prompt" hint={there ? "For requests that do not say." : "The engine was started without 2-bit copies, so every prompt is read in full quality."}>
      {(c) => <Select {...c} className="w-full" disabled={!there} value={performance ? "performance" : "quality"} onChange={(v) => onChange(v === "performance")} options={[
        { value: "quality", title: "Off (quality)", about: "Every expert is computed as the model pack stores it." },
        { value: "performance", title: "On (performance)", about: "A faster start for new parts under about 6,000 tokens. Longer ones are read without copies." },
      ]} />}
    </Field>
  )
}
