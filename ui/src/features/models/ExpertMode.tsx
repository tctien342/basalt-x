import { Field, Select } from "@/components/ui/fields"
import type { ExpertModeRow } from "./domain"

/** Which experts an alias's router picks among: the whole model, or a list the server has. */
export function ExpertMode({ modes, value, onChange }: { modes: ExpertModeRow[]; value: string; onChange(id: string): void }) {
  const now = modes.find((m) => m.id === value), total = now?.of ?? 0
  return (
    <Field label="Experts" className="sm:col-span-2" hint={now
      ? `${now.about}${total ? ` ${Math.round((100 * now.kept) / total)}% of the experts, so more of them are on the cards.` : ""}`
      : value === "full" ? "All of them. A smaller set is a better fit for the cards, but knows less outside its field." : "This list is no longer on the server: requests to the alias fail until another is picked."}>
      {(c) => (
        <Select {...c} className="w-full" value={value} onChange={(e) => onChange(e.target.value)}>
          <option value="full">Full model</option>
          {modes.map((m) => <option key={m.id} value={m.id}>{m.name}</option>)}
          {!now && value !== "full" ? <option value={value}>{value} (gone)</option> : null}
        </Select>
      )}
    </Field>
  )
}
