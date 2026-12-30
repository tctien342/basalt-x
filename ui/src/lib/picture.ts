// Pictures of a conversation. One in the owner's file storage has an address there, which the browser loads itself when it comes near. A picture that is in the page's data (a data: address, often megabytes): the browser gets it only when it comes near the window, and then as a blob, which it reads beside the page.
const NEAR = "800px"

function bytesOf(data: string): Uint8Array<ArrayBuffer> {
  const s = atob(data.slice(data.indexOf(",") + 1)), out = new Uint8Array(s.length)
  for (let i = 0; i < s.length; i++) out[i] = s.charCodeAt(i)      // Uint8Array.from calls a function for each byte: ten times as slow
  return out
}

/** Width and height as a PNG says them at its start; null for other kinds. */
export function pngSize(data: string): [number, number] | null {
  if (!data.startsWith("data:image/png;base64,iVBORw0KGgo")) return null
  try {
    const b = new DataView(bytesOf(data.slice(0, 22 + 32)).buffer), w = b.getUint32(16), h = b.getUint32(20)
    return w && h ? [w, h] : null
  } catch { return null }
}

let home = ""
const FILE = /^(?:[A-Za-z0-9_-]+\/)*\d{8}\/[0-9a-f]{32}\/[A-Za-z0-9._-]+\.(?:png|jpe?g|webp|gif)(?:#\d+x\d+)?$/i
const listeners = new Set<() => void>()
/** Where the server stores files for the user (serve/file_store.py): the only address from which a picture in a text is loaded. */
export const pictureHome = {
  get: () => home,
  set(to: string) { if (to !== home) { home = to; for (const f of listeners) f() } },
  subscribe(f: () => void) { listeners.add(f); return () => { listeners.delete(f) } },
}
export const ours = (url: string): boolean => !!home && url.startsWith(home) && FILE.test(url.slice(home.length))

const ANY = /^(?:[A-Za-z0-9_-]+\/)*\d{8}\/[0-9a-f]{32}\/(?!\.\.?(?:[?#]|$))([A-Za-z0-9._-]+)(?:\?[^#\s]*)?(?:#\d+x\d+)?$/
/** The name of the file in the owner's storage that a link leads to, also a signed one; null for any other address. */
export const storedName = (url: string): string | null => (home && url.startsWith(home) ? ANY.exec(url.slice(home.length))?.[1] ?? null : null)

/** Width and height, where they are known before it is there: the server writes them behind the address of a stored one. */
export function sidesOf(src: string): [number, number] | null {
  const said = src.startsWith("data:") ? null : /#(\d+)x(\d+)$/.exec(src)
  return said ? (Number(said[1]) && Number(said[2]) ? [Number(said[1]), Number(said[2])] : null) : pngSize(src)
}

const loads = new WeakMap<Element, () => void>()
let near: IntersectionObserver | undefined

/** Has it loaded now, wherever it is: the next one of an open gallery. */
export function loadNow(img: Element): void { near?.unobserve(img); const load = loads.get(img); loads.delete(img); load?.() }

/** Shows `data` in `img` once it is near. `ready`: its address then. Returns what lets go of it. */
export function lazyPicture(img: HTMLImageElement, data: string, ready?: (url: string) => void): () => void {
  if (/^https?:/.test(data)) { img.setAttribute("loading", "lazy"); img.setAttribute("referrerpolicy", "no-referrer") }
  if (typeof IntersectionObserver === "undefined" || !data.startsWith("data:")) { img.setAttribute("src", data); ready?.(data); return () => {} }
  let made = ""
  img.setAttribute("decoding", "async")
  near ??= new IntersectionObserver((seen) => { for (const e of seen) if (e.isIntersecting) { loadNow(e.target) } }, { rootMargin: NEAR })
  loads.set(img, () => {
    made = URL.createObjectURL(new Blob([bytesOf(data)], { type: data.slice(5, data.indexOf(";")) }))
    img.src = made
    ready?.(made)
  })
  near.observe(img)
  return () => { near!.unobserve(img); loads.delete(img); if (made) URL.revokeObjectURL(made) }
}
