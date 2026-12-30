// A picture that is in the page's data (a data: address, often megabytes): the browser gets it only when it comes near the window, and then as a blob, which it reads beside the page.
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

const loads = new WeakMap<Element, () => void>()
let near: IntersectionObserver | undefined

/** Shows `data` in `img` once it is near. `ready`: its address then. Returns what lets go of it. */
export function lazyPicture(img: HTMLImageElement, data: string, ready?: (url: string) => void): () => void {
  if (typeof IntersectionObserver === "undefined" || !data.startsWith("data:")) { img.setAttribute("src", data); ready?.(data); return () => {} }
  let made = ""
  img.setAttribute("decoding", "async")
  near ??= new IntersectionObserver((seen) => { for (const e of seen) if (e.isIntersecting) { near!.unobserve(e.target); loads.get(e.target)?.() } }, { rootMargin: NEAR })
  loads.set(img, () => {
    made = URL.createObjectURL(new Blob([bytesOf(data)], { type: data.slice(5, data.indexOf(";")) }))
    img.src = made
    ready?.(made)
  })
  near.observe(img)
  return () => { near!.unobserve(img); loads.delete(img); if (made) URL.revokeObjectURL(made) }
}
