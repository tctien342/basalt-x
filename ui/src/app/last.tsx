/** The menu leads to where one was last in each area: the tab, its filters and what was open. Kept as long as this tab of the browser. */
import { useEffect, useState } from "react"
import { Navigate, useLocation } from "react-router"

import { getPlaces, setPlaces } from "@/lib/storage"
import { placeOf, type NavEntry } from "./routes"

/** By the address of the entry. */
export type Places = Readonly<Record<string, string>>

/** What to keep of an address; undefined for an entry without views (the chat remembers its conversation itself) and for something new that was only begun. */
export function worthKeeping(pathname: string, search: string): { of: string; at: string } | undefined {
  const at = placeOf(pathname)
  if (!at?.view) return undefined
  const query = new URLSearchParams(search), begun = pathname.endsWith("/new")
  query.delete("new")
  const rest = query.toString()
  return { of: at.entry.to, at: begun ? at.view.to : pathname + (rest ? `?${rest}` : "") }
}

/** Only addresses that still belong to their entry: a newer page may have moved a view. */
const known = (kept: Places): Places => Object.fromEntries(Object.entries(kept).filter(([of, at]) => { const [path, search = ""] = at.split("?"); return worthKeeping(path, search)?.of === of }))

/** Where an entry of the menu leads: from elsewhere to the place one left, from within it to its first view. */
export function useLastPlaces(): (entry: NavEntry) => string {
  const { pathname, search } = useLocation(), [places, setAll] = useState<Places>(() => known(getPlaces()))
  const now = worthKeeping(pathname, search), here = placeOf(pathname)?.entry
  if (now && places[now.of] !== now.at) setAll({ ...places, [now.of]: now.at })
  useEffect(() => setPlaces(places), [places])
  return (entry) => (entry === here ? entry.to : places[entry.to] ?? entry.to)
}

/** Goes along with a click in the menu. */
export const LED = { led: true }
/** In what a page says when it has not (or no longer) what its address names: whom the menu led here gets the list instead. */
export function OrTheList() {
  const { pathname, state } = useLocation(), at = placeOf(pathname)
  return (state as typeof LED | null)?.led && at?.view && at.view.to !== pathname ? <Navigate to={at.view.to} replace /> : null
}
