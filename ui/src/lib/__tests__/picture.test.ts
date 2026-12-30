// Pictures in the text load when they come near.
import { afterEach, expect, test } from "bun:test"

const real = globalThis.IntersectionObserver
afterEach(() => { globalThis.IntersectionObserver = real })
// 1200 x 2080, the start of a PNG
const PNG = `data:image/png;base64,${btoa(String.fromCharCode(0x89, 0x50, 0x4e, 0x47, 13, 10, 26, 10, 0, 0, 0, 13, 0x49, 0x48, 0x44, 0x52, 0, 0, 4, 0xb0, 0, 0, 8, 0x20, 8, 6, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13))}`

test("a picture gets its data once, when it is near, and gives it back", async () => {
  const watched = new Set<Element>()
  let tell: (e: unknown[]) => void = () => {}
  globalThis.IntersectionObserver = class { constructor(f: typeof tell) { tell = f } observe(e: Element) { watched.add(e) } unobserve(e: Element) { watched.delete(e) } } as never
  const { lazyPicture, pngSize } = await import(`../picture.ts?${Math.random()}`) as typeof import("../picture")
  const img = document.createElement("img"), told: string[] = [], free = lazyPicture(img, PNG, (u) => told.push(u))
  expect([img.getAttribute("src"), watched.has(img)]).toEqual([null, true])
  tell([{ isIntersecting: false, target: img }])
  expect(told).toEqual([])
  tell([{ isIntersecting: true, target: img }])
  expect([told.length, told[0].startsWith("blob:"), img.src === told[0], watched.has(img)]).toEqual([1, true, true, false])
  free()
  expect(pngSize(PNG)).toEqual([1200, 2080])
  expect([pngSize("data:image/png;base64,iVBORw0KGgo="), pngSize("data:image/jpeg;base64,AAAA")]).toEqual([null, null])
})
