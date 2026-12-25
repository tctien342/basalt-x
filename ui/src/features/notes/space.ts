/** Whose notes the page shows: the shared ones (""), or those of a namespace, which only the aliases with its name use. */
import { createContext, useContext } from "react"

import { api, type NotesApi } from "@/api/client"
import type { NotesSpace } from "@/api/types"

export const Notes = createContext<NotesApi>(api.notes)
export const useNotes = (): NotesApi => useContext(Notes)

/** For the tab: a reload opens the same notes, for the number in the address is a note of that store. */
const KEY = "basalt.notes.space"
export function getSpace(): string { try { return sessionStorage.getItem(KEY) ?? "" } catch { return "" } }
export function keepSpace(name: string): void { try { if (name) sessionStorage.setItem(KEY, name); else sessionStorage.removeItem(KEY) } catch { /* the page works without */ } }

export const spaceLabel = (s: NotesSpace): string => `${s.name || "Shared"} (${s.live})`
/** Who reads and writes them. */
export const spaceUsers = (s: NotesSpace): string => (!s.name ? "Every alias without notes of its own"
  : !s.aliases.length ? "No alias uses these notes now" : s.aliases.length > 3 ? `Only ${s.aliases.length} aliases` : `Only ${s.aliases.join(", ")}`)
