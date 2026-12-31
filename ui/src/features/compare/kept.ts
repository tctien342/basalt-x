// The last runs, kept in this browser. They hold whole pages with their thinking, some MB together: localStorage is too small and the chat needs its room there, so they lie in
// IndexedDB. Every call may fail (a full disk, a private window); the page goes on without.
import type { Run } from "./domain"

export const KEEP = 20
export interface Kept { list(): Promise<Run[]>; put(run: Run): Promise<void>; remove(id: string): Promise<void> }

const NAME = "basalt.compare", TABLE = "runs"
const answer = <T>(r: IDBRequest<T>) => new Promise<T>((ok, no) => { r.onsuccess = () => ok(r.result); r.onerror = () => no(r.error) })

let db: Promise<IDBDatabase> | null = null
function open(): Promise<IDBDatabase> {
  return (db ??= new Promise<IDBDatabase>((ok, no) => {
    if (typeof indexedDB === "undefined") return no(new Error("This browser keeps nothing."))
    const r = indexedDB.open(NAME, 1)
    r.onupgradeneeded = () => { r.result.createObjectStore(TABLE, { keyPath: "id" }) }
    r.onsuccess = () => { r.result.onclose = () => { db = null }; ok(r.result) }
    r.onerror = () => no(r.error)
  }).catch((e) => { db = null; throw e }))
}
const table = async (mode: IDBTransactionMode) => (await open()).transaction(TABLE, mode).objectStore(TABLE)
/** Written only when the whole transaction is: a full disk says so at its end. */
async function write(act: (t: IDBObjectStore) => void): Promise<void> {
  const t = await table("readwrite")
  await new Promise<void>((ok, no) => {
    t.transaction.oncomplete = () => ok()
    t.transaction.onabort = t.transaction.onerror = () => no(t.transaction.error)
    act(t)
  })
}

export const browserKept: Kept = {
  list: async () => answer((await table("readonly")).getAll() as IDBRequest<Run[]>),
  put: (run) => write((t) => { t.put(run) }),
  remove: (id) => write((t) => { t.delete(id) }),
}
