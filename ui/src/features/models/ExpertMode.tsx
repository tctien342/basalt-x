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
          <span>Read the prompt with all experts<span className="block text-sm text-fg-3">Better answers on knowledge and in Vietnamese. Long prompts are read more slowly.</span></span>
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

/** Adaptive K: how many experts one word uses. 0 is off: the model's own ten, always. */
export function AdaptiveK({ value, onChange }: { value: number; onChange(k: number): void }) {
  return (
    <div className="grid gap-4 sm:grid-cols-2">
      <label className="flex items-start gap-3 sm:col-span-2">
        <Switch label="As many experts a word as it needs" checked={value > 0} onCheckedChange={(on) => onChange(on ? 16 : 0)} />
        <span>As many experts a word as it needs<span className="block text-sm text-fg-3">Off, every word uses 10 in each layer. Max thinking always uses its full number.</span></span>
      </label>
      {value > 0 ? (
        <Field label="At most" hint="In the last third of the layers, for words that spread over many experts. Elsewhere it is 10.">
          {(c) => <Select {...c} className="w-full" value={String(value)} onChange={(n) => onChange(Number(n))} options={[16, 15, 14, 13, 12, 11, 10].map((n) => ({
            value: String(n), title: `${n} experts`, about: n === 16 ? "As max thinking does" : n === 10 ? "Never more than usual: the fastest, a little less exact" : undefined,
          }))} />}
        </Field>
      ) : null}
    </div>
  )
}

/** Q2 for missed experts: which tokens may use the 2-bit copy of one that no card holds. `there`: the engine has the copies. */
export function MissedExperts({ value, there, onChange }: { value: MissedQ2; there: boolean; onChange(v: MissedQ2): void }) {
  return (
    <Field label="2-bit copies of missed experts" hint={there ? "For requests that do not say." : "The engine was started without 2-bit copies, so every expert is computed in full."}>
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
    <Field label="Reading short prompts" hint={there ? "For requests that do not say. How the reply is written has its own settings." : "The engine was started without 2-bit copies, so every prompt is read in full quality."}>
      {(c) => <Select {...c} className="w-full" disabled={!there} value={performance ? "performance" : "quality"} onChange={(v) => onChange(v === "performance")} options={[
        { value: "quality", title: "Quality", about: "Every expert is computed as the model pack stores it." },
        { value: "performance", title: "Performance", about: "A faster start for new parts under about 6,000 tokens. Longer ones are read as in Quality." },
      ]} />}
    </Field>
  )
}
