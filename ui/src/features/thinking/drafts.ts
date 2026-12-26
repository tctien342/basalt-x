/** What was changed in the editor and not saved, by template ("new": the one without a name yet). It outlasts leaving the page and loading it anew, so nothing asks before one leaves. */
import { useSyncExternalStore } from "react"

import { phase, type Draft } from "./domain"

/** `of`: when the entry that it was made from was saved. */
export interface Unsaved { draft: Draft; of: number }
const KEY = "basalt.thinking.drafts"
function kept(): Record<string, Unsaved> {
  try {
    const all = JSON.parse(sessionStorage.getItem(KEY) ?? "{}") as Record<string, Unsaved>
    return Object.fromEntries(Object.entries(all).map(([k, u]) => [k, { ...u, draft: { ...u.draft, phases: u.draft.phases.map((p) => phase(p.text, p.share)) } }]))
  } catch { return {} }
}
let all = kept()
const subscribers = new Set<() => void>()
export function keepDraft(name: string, to: Unsaved | null) {
  const { [name]: _, ...rest } = all
  all = to ? { ...rest, [name]: to } : rest
  try { sessionStorage.setItem(KEY, JSON.stringify(all)) } catch { /* then until the page is closed */ }
  for (const f of subscribers) f()
}
export const unsavedOf = (name: string): Unsaved | undefined => all[name]
export const useDrafts = () => useSyncExternalStore((f) => (subscribers.add(f), () => { subscribers.delete(f) }), () => all)
