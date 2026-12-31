import { useId } from "react"
import { cn } from "cn"

import { Switch } from "@/components/ui/fields"
import { WhoDoes } from "@/features/engine/helper-panel"
import { Segmented } from "@/components/ui/segmented"
import { ClientSetup } from "./ClientSetup"
import { BASES, cellsName, contextWords, sizeName, SIZES, stretchOf, whyNot, type Context, type ContextChoices, type Size } from "./context"
import { ContextPicture } from "./ContextPicture"

const ABOUT: Record<Size, string> = {
  65536: "For helpers with short tasks.",
  131072: "For a long document or a small project.",
  262144: "As far as the model was made for.",
  524288: "The default. Twice what the model was made for.",
  1048576: "Four times what the model was made for. A first question with about 1M tokens takes about 8 minutes to read, the next ones start at once.",
  infinity: "A conversation of any length. Its old part is folded, and looked up when it is needed.",
}

/** How much of a conversation the alias reads at once. `can`: what the running engine and server do. */
export function ContextSize({ model, value, can, onChange }: { model: string; value: Context; can: ContextChoices; onChange(c: Context): void }) {
  const name = useId(), stretch = stretchOf(value), noStretch = stretch ? whyNot({ ...value, rope: stretch }, can) : "", now = whyNot(value, can), endless = value.size === "infinity"
  return (
    <div className="grid gap-5">
      <ContextPicture c={value} />
      {now ? <p role="status" className="text-sm text-warn">This alias is set to {contextWords(value)}, which cannot be used now. {now} Pick another size, or start the engine for it.</p> : null}
      <fieldset className="min-w-0">
        <legend className="mb-2 font-medium">Size</legend>
        <div className="divide-y divide-line border-y border-line">
          {SIZES.map((size) => {
            const why = whyNot({ size, base: BASES[0] }, can), on = value.size === size
            return (
              <label key={size} className={cn("flex items-start gap-3 px-2 py-2.5 transition-colors", why ? "cursor-not-allowed" : "cursor-pointer hover:bg-raised", on && "bg-raised")}>
                <input type="radio" name={name} aria-label={sizeName(size)} checked={on} disabled={!!why && !on} onChange={() => onChange(size === "infinity" ? { size, base: BASES[0] } : { size })} className="mt-0.5 size-4 shrink-0 accent-(--fg)" />
                <span className={cn("num w-16 shrink-0 font-medium", why && "text-fg-3")}>{sizeName(size)}</span>
                <span className="min-w-0 text-sm/5.5 text-pretty text-fg-3">{ABOUT[size]}{why ? <span className="block text-fg-2">{why}</span> : null}</span>
              </label>
            )
          })}
        </div>
      </fieldset>
      {endless ? (
        <div className="grid justify-items-start gap-1.5">
          <p className="font-medium">Read at a time</p>
          <Segmented label="Read at a time" value={String(value.base ?? BASES[0])} onChange={(b) => onChange({ size: "infinity", base: Number(b) })}
            options={BASES.filter((b) => b === value.base || !whyNot({ size: "infinity", base: b }, can)).map((b) => ({ value: String(b), label: cellsName(b) }))} />
          <p className="text-sm text-pretty text-fg-3">{whyNot({ size: "infinity", base: BASES[1] }, can) || "512K keeps about twice as much word for word."}</p>
          <WhoDoes jobs={["chat-folds"]} />
        </div>
      ) : null}
      {stretch ? (
        <label className="flex items-start gap-3">
          <Switch label={`Stretched RoPE ×${stretch}`} checked={value.rope === stretch} disabled={!!noStretch && !value.rope} onCheckedChange={(on) => onChange({ size: value.size, base: value.base, ...(on ? { rope: stretch } : {}) })} />
          <span>Stretched RoPE ×{stretch}<span className="block text-sm text-pretty text-fg-3">{noStretch || (stretch === 2
            ? "Measured on 9 December with 300K to 500K of text: ×2 found 33 of 36 hidden codes, the model's own RoPE 36 of 36. Questions over several texts showed no clear difference."
            : "Measured on 30 December: with 1M tokens ×4 found 16 of 16 hidden values, the model's own RoPE 15 of 16. With 548K both found all, but ×4 joined a number wrong once.")}</span></span>
        </label>
      ) : null}
      {endless ? <>
        <p className="text-sm text-pretty text-fg-2">The conversation can be of any length, but the model does not remember every detail of it word for word. It looks old parts up when it needs them.</p>
        <ClientSetup model={model} />
      </> : null}
    </div>
  )
}
