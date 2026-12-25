import { Field } from "@/components/ui/fields"
import { Select } from "@/components/ui/select"
import type { ExpertModeRow } from "./domain"

/** Which experts an alias's router picks among: the whole model, or a list the server has. */
export function ExpertMode({ modes, value, onChange }: { modes: ExpertModeRow[]; value: string; onChange(id: string): void }) {
  const now = modes.find((m) => m.id === value), total = now?.of ?? 0
  return (
    <Field label="Experts" className="sm:col-span-2" hint={now
      ? `${now.about}${total ? ` ${Math.round((100 * now.kept) / total)}% of the experts, so more of them are on the cards.` : ""}`
      : value === "full" ? "All of them. A smaller set is a better fit for the cards, but knows less outside its field." : "This list is no longer on the server: requests to the alias fail until another is picked."}>
      {(c) => (
        <Select {...c} className="w-full" value={value} onChange={onChange} options={[
          { value: "full", title: "Full model", about: "All experts: knows the most." },
          ...modes.map((m) => ({ value: m.id, title: m.name, about: m.about, group: m.id.startsWith("auto-") ? "Chosen for each message" : "Fixed lists" })),
          ...(!now && value !== "full" ? [{ value, title: `${value} (gone)`, about: "No longer on the server." }] : []),
        ]} />
      )}
    </Field>
  )
}
