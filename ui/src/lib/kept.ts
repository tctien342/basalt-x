/** Files that this browser keeps for the next visit, each by its key. Where it keeps nothing (a private window), `get` finds none and they are made again. `name`: the database, `store`: the one table in it. */
export function kept(name: string, store: string) {
  const base = new Promise<IDBDatabase | null>((done) => {
    if (typeof indexedDB === "undefined") return done(null)
    const r = indexedDB.open(name, 1)
    r.onupgradeneeded = () => { r.result.createObjectStore(store) }
    r.onsuccess = () => done(r.result)
    r.onerror = r.onblocked = () => done(null)
  })
  return {
    async get(key: string): Promise<Blob | undefined> {
      try {
        const r = (await base)?.transaction(store).objectStore(store).get(key)
        return r && await new Promise((done) => { r.onsuccess = () => done(r.result as Blob | undefined); r.onerror = () => done(undefined) })
      } catch { return undefined }
    },
    async put(key: string, file: Blob): Promise<void> { try { (await base)?.transaction(store, "readwrite").objectStore(store).put(file, key) } catch { /* it is made again then */ } },
  }
}
