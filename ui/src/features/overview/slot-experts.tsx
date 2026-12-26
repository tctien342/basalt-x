/** Under a slot at work, and paler for a while after: its LoRA adapters, the experts it may pick, and how many a token uses. Nothing for a slot of the plain model. */
import { cn } from "cn"

import type { SlotRow } from "@/api/types"
import { Roll } from "@/components/motion"
import { fixed, int, isNum } from "@/lib/format"
import { spread } from "@/scene/training"

const CELLS = 32, TURN = spread(CELLS, CELLS), PIPS = 16, OWN_K = 10

/** What it says; null: nothing. */
export function expertsText(s: SlotRow): { set: string | null; how: string; k: string | null } | null {
  const x = s.experts
  if (!s.is_processing || !x || (x.kept >= x.of && !x.least && !x.k)) return null
  const chooses = !!x.auto && s.state === "prefill", moves = isNum(x.least) && isNum(x.most)
  return {
    set: x.kept >= x.of && !moves ? null : chooses ? "Reads with all, then chooses" : `${int(x.kept)} of ${int(x.of)}`,
    how: `${x.name ?? "Experts"}: ${chooses ? "the prompt is read with all experts, then its own are chosen" : `each word picks among ${int(x.kept)} of the ${int(x.of)} experts of a layer`}${moves ? `, and the number moves between ${int(x.least)} and ${int(x.most)}` : ""}.`,
    k: x.k ? (isNum(x.k.mean) ? fixed(x.k.mean, 1) : `${x.k.least} to ${x.k.most}`) : null,
  }
}

export function SlotExperts({ slot: now, color }: { slot: SlotRow; color: string }) {
  const past = !now.is_processing && !!now.last, slot = past ? { ...now.last!, state: "idle" } : now
  const text = expertsText(slot), loras = slot.is_processing ? slot.loras ?? [] : []
  if (!text && !loras.length) return null
  return (
    <div className={cn("arrive mt-1.5 grid grid-cols-[minmax(0,1fr)] gap-1 text-xs text-fg-3 transition-[filter,opacity] duration-700", past && "opacity-45 saturate-50 **:[animation-play-state:paused]")}>
      {loras.length ? (
        <div className="flex items-center gap-2" title={`LoRA: ${loras.join(", ")}`}>
          <span className="w-14 shrink-0">LoRA</span>
          <span aria-hidden="true" className="lora-wind h-1 min-w-4 flex-1 rounded-full" style={{ ["--own" as string]: color }} />
          <span className="max-w-32 truncate text-fg-2">{loras[0]}</span>{loras.length > 1 ? <span className="num shrink-0">+{loras.length - 1}</span> : null}
        </div>
      ) : null}
      {text ? <Picks slot={slot} text={text} color={color} /> : null}
    </div>
  )
}

function Picks({ slot, text, color }: { slot: SlotRow; text: NonNullable<ReturnType<typeof expertsText>>; color: string }) {
  const x = slot.experts!, share = x.auto && slot.state === "prefill" ? 1 : x.kept / x.of, k = x.k
  return (
    <>
      {text.set ? (
        <div className="flex items-center gap-2" title={text.how}>
          <span className="w-14 shrink-0 truncate">{x.name ?? "Experts"}</span>
          {/* a cell is a thirty-second of a layer: it lights when the slot may pick it */}
          <span aria-hidden="true" className="relative grid h-2 min-w-0 flex-1 grid-cols-32 gap-px">
            {TURN.map((turn, i) => <i key={i} className={cn("rounded-[1px] transition-[background-color,opacity,transform] duration-500", turn < share ? "opacity-90" : "scale-y-50 opacity-25")} style={{ background: turn < share ? color : "var(--fg-3)", transitionDelay: `${i * 14}ms` }} />)}
            {slot.state === "prefill" && x.auto ? <i className="absolute inset-y-0 left-0 w-1/3 animate-[seek_1.6s_ease-in-out_infinite] bg-linear-to-r from-transparent via-fg/60 to-transparent motion-reduce:hidden" /> : null}
          </span>
          <span className="num shrink-0 text-fg-2">{slot.state === "prefill" && x.auto ? "Choosing" : <Roll>{text.set}</Roll>}</span>
        </div>
      ) : null}
      {k ? (
        <div className="flex items-center gap-2" title={`A word uses ${k.least} to ${k.most} experts of a layer, as many as it needs. The model's own number is ${OWN_K}; more than that only in the last third of the layers.`}>
          <span className="w-14 shrink-0">A word</span>
          <span aria-hidden="true" className="flex h-2 min-w-0 flex-1 items-center gap-0.75">
            {Array.from({ length: Math.max(PIPS, k.most) }, (_, i) => {
              const n = i + 1, open = n > k.least && n <= k.most
              return <i key={n} className={cn("size-1.5 rounded-full", n > k.most && "opacity-20", open && slot.state === "decoding" && "animate-[pulse-dot_1.1s_ease-in-out_infinite] motion-reduce:animate-none")}
                style={{ background: n <= k.least ? color : open ? `color-mix(in oklab, ${color} ${n > OWN_K ? 35 : 65}%, var(--fg))` : "var(--fg-3)", opacity: open ? (isNum(k.mean) ? (n <= k.mean ? 0.95 : 0.4) : 0.6) : undefined, animationDelay: `${(i * 137) % 900}ms` }} />
            })}
          </span>
          <span className="num shrink-0 text-fg-2">{isNum(k.mean) ? <><Roll>{text.k!}</Roll> experts</> : `${text.k} experts`}</span>
        </div>
      ) : null}
    </>
  )
}
