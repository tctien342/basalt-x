// The two chips the Monitor list and reader share: the state chip (a square
// indicator + the word, never colour alone — DESIGN.md §3/§9) and the model
// badges (variantParts split: "qwen4-35b-uncen-writer:looped" renders as
// uncen / writer / looped, plan Task 4's variant-badge surface).
import { variantParts } from "@/lib/variants"
import { t } from "@/lib/strings"

export function StateChip({ state, httpStatus }: { state?: string; httpStatus?: number | null }) {
  const s = state ?? ""
  return (
    <span className="state" data-s={s}>
      {s === "error" ? t("monitor.row.httpError", { status: httpStatus != null ? String(httpStatus) : "" }) : s}
    </span>
  )
}

/**
 * The reader's model: plain text while the id carries nothing to split, one
 * thin bordered chip per part/context/tag once it does (the split base is the
 * engine model name, e.g. "qwen4-35b-base" of "qwen4-35b-uncen-writer").
 */
export function ModelBadges({ model, base }: { model: string | null | undefined; base: string }) {
  const v = variantParts(model, base)
  const labels = [...v.parts, v.ctx, v.tag].filter(Boolean)
  if (labels.length <= 1) return <>{model ?? ""}</>
  return (
    <span className="mon-model">
      {labels.map((label) => (
        <span className="mon-chip" key={label}>
          {label}
        </span>
      ))}
    </span>
  )
}
