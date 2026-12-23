/** How many dialogs are open that leave the chat usable beside them (`beside` of Sheet and Modal). The chat then moves out of their way. */
let open = 0
const subscribers = new Set<() => void>()
const add = (n: number) => { open += n; for (const f of subscribers) f() }

export const besideOpen = {
  get: () => open > 0,
  subscribe(f: () => void) { subscribers.add(f); return () => { subscribers.delete(f) } },
  /** Call the answer when the dialog closes. */
  enter() { add(1); return () => add(-1) },
}
