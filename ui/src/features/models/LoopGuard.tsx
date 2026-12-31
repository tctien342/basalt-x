/** The loop guard for the replies of one alias (`defaults.loop_guard`): as the engine has it, or lower. */
import { Field } from "@/components/ui/fields"
import { Select } from "@/components/ui/select"
import { Explained, GuardArt } from "./Art"
import { guardOf, LOOP_GUARD, type LoopGuardMode } from "./domain"

const DOES: Record<LoopGuardMode, string> = {
  full: "Thinking that repeats itself is closed, so that the answer begins. An answer that repeats itself for very long is ended. A tool call that repeats itself is dropped and written again.",
  observe: "A reply that repeats itself goes on. The engine only writes it to its log.",
  off: "Nobody watches: a reply that repeats itself runs to its token limit.",
}

export function LoopGuard({ value, engine, onChange }: { value: LoopGuardMode | undefined; engine: LoopGuardMode; onChange(mode: LoopGuardMode | undefined): void }) {
  const now = guardOf(value, engine)
  return (
    <div className="grid gap-3">
      <Explained art={<GuardArt mode={now} />}>{DOES[now]}</Explained>
      <Field label="Loop guard" hint={value && now !== value ? `The engine's loop guard is set to ${LOOP_GUARD[engine]}, which is lower, so that counts for this alias too.` : "An alias can only lower what the Engine page says. A mode that a request names comes first."}>
        {(c) => (
          <Select {...c} className="w-full" value={value ?? ""} onChange={(mode) => onChange((mode || undefined) as LoopGuardMode | undefined)} options={[
            { value: "", title: "As the engine is set", about: `Now ${LOOP_GUARD[engine]}. Follows the Engine page, also when that changes.` },
            { value: "observe", title: LOOP_GUARD.observe, about: "Repeats are written to the log, the reply is left alone." },
            { value: "off", title: LOOP_GUARD.off, about: "For work where repeats are wanted, such as long tables or test data." },
          ]} />
        )}
      </Field>
    </div>
  )
}
