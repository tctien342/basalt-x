/** The seats for the chat's button in the dialogs that leave the chat usable (`beside` of Sheet and Modal), the last opened one last.
 *  Wherever else it stood it would lie over something: such a dialog may fill the window. */
let seats: HTMLElement[] = []
const subscribers = new Set<() => void>()
const put = (now: HTMLElement[]) => { seats = now; for (const f of subscribers) f() }

export const besideSeat = {
  /** Null while no such dialog is open. */
  get: (): HTMLElement | null => seats.at(-1) ?? null,
  subscribe(f: () => void) { subscribers.add(f); return () => { subscribers.delete(f) } },
  /** The `ref` of the seat. */
  ref(el: HTMLElement | null) { if (!el) return; put([...seats, el]); return () => put(seats.filter((s) => s !== el)) },
}
