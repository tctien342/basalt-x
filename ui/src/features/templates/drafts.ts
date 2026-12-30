/** Text that was changed and not saved, by template. It lies in this browser, one entry each, so it outlasts a reload, a crash and a closed tab. */
import { useSyncExternalStore } from "react"

/** `rev`: the version it was made from. */
export interface Draft { source: string; rev: number; at: number }
const KEY = "basalt.templates.draft."
const store = (): Storage | null => { try { return localStorage } catch { return null } }
function load(): Record<string, Draft> {
  const all: Record<string, Draft> = {}, s = store()
  for (let i = 0; s && i < s.length; i++) {
    const key = s.key(i)
    if (!key?.startsWith(KEY)) continue
    try { const d = JSON.parse(s.getItem(key)!) as Draft; if (typeof d.source === "string") all[key.slice(KEY.length)] = d } catch { /* not ours */ }
  }
  return all
}
let all = load()
const subscribers = new Set<() => void>(), tell = () => { for (const f of subscribers) f() }
/** False: the browser did not take it, so it lasts only until the page is closed. */
export function keepDraft(id: string, to: Draft | null): boolean {
  const { [id]: _, ...rest } = all
  all = to ? { ...rest, [id]: to } : rest
  let kept = true
  try { if (to) localStorage.setItem(KEY + id, JSON.stringify(to)); else localStorage.removeItem(KEY + id) } catch { kept = false }
  tell()
  return kept
}
/** Reads them anew: another tab has changed one, or a test did. */
export const reloadDrafts = () => { all = load(); tell() }
const other = (e: StorageEvent) => { if (!e.key || e.key.startsWith(KEY)) reloadDrafts() }
const subscribe = (f: () => void) => {
  if (!subscribers.size) window.addEventListener("storage", other)
  subscribers.add(f)
  return () => { subscribers.delete(f); if (!subscribers.size) window.removeEventListener("storage", other) }
}
export const useDrafts = () => useSyncExternalStore(subscribe, () => all)
export const draftOf = (id: string): Draft | undefined => all[id]
