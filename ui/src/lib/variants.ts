/**
 * Ported from serve/web/basalt-x.js (the vanilla behavioural spec), verbatim
 * logic: how a request's model alias splits into variant, context and tag
 * badges. serve/tests/test_web_variants.cjs pins the splits; the bun port of
 * its assertions lives in src/lib/__tests__/variants.test.ts.
 *
 * The engine model's family prefix ("qwen4-35b-" of "qwen4-35b-base") is
 * dropped; each dash part plus a ":tag" suffix becomes a badge
 * ("qwen4-35b-uncen-writer:looped" -> uncen / writer / looped). A base without
 * a "-base" name is its own stem ("qwen3.8-flash-next" -> default), and a
 * trailing context suffix ("-512k") splits off into its own Context badge.
 * Ids outside the stem keep their whole name.
 */

export interface VariantParts {
  /** The badge name: the variant chain ("uncen-writer"), "base"/"default" for the engine model, or the whole id. */
  name: string
  /** Dash-split parts of the name — one badge each. */
  parts: string[]
  /** A ":tag" suffix (e.g. "looped"). */
  tag: string
  /** A trailing context suffix split off the id (e.g. "512k"); replaces the n_ctx badge. */
  ctx: string
}

export function variantParts(model: string | null | undefined, base = ""): VariantParts {
  const id = String(model ?? "")
  const at = id.indexOf(":")
  const full = at < 0 ? id : id.slice(0, at)
  const tag = at < 0 ? "" : id.slice(at + 1)
  const ck = /-(\d+k)$/.exec(full)
  const ctx = ck ? ck[1] : ""
  const head = ck ? full.slice(0, ck.index) : full
  const named = (base || "").endsWith("-base")
  const stem = named ? base.slice(0, -5) : base || ""
  let name = head
  let short = false
  if (stem.includes("-")) {
    if (head === base || (head === stem && named)) {
      name = named ? "base" : "default"
      short = true
    } else if (head.startsWith(stem + "-") && head.length > stem.length + 1) {
      name = head.slice(stem.length + 1)
      short = true
    }
  }
  return { name, parts: short ? name.split("-") : [name], tag, ctx }
}

/** The badge label for a model id: its parts, context and tag joined (vanilla `variantLabel`). */
export function variantLabel(model: string | null | undefined, base = ""): string {
  const v = variantParts(model, base)
  return [...v.parts, v.ctx, v.tag].filter(Boolean).join(" · ")
}
