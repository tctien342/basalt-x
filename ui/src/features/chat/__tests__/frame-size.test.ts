/** How high a preview is: the shape of a screen, higher for a higher page, and still for one that is as high as the frame it gets. */
import { expect, test } from "bun:test"

import { heard, shownOf, sizesOf, startOf, type Height, type Sizes } from "../frame-size"
import { frameDoc, svgOf } from "../preview"

const DESK = sizesOf({ width: 734, tall: 950 })
/** A page that is so high in a frame of that height; it says it after each change, as long as there is something to say. */
function shows(page: (view: number) => number, h: Height = startOf(DESK)) {
  const seen = [shownOf(h)]
  let said = ""
  for (let i = 0; i < 50; i++) {
    const now = `${page(h.at)} ${h.at}`
    if (now === said) return { h, seen }
    said = now
    h = heard(h, page(h.at), h.at)
    if (shownOf(h) !== seen.at(-1)) seen.push(shownOf(h))
  }
  throw new Error("it never rests")
}

test("a screen in the place it has, and never more than its part of the window", () => {
  const of = (width: number, tall: number, phone = false) => Object.values(sizesOf({ width, tall, phone })) as number[]
  expect([DESK, sizesOf({ width: 734, tall: 1080 })]).toEqual([{ base: 459, most: 713 }, { base: 459, most: 810 }])
  expect([of(734, 700), of(1200, 700), of(356, 844), of(390, 950, true), of(734, 300), of(0, 0)]).toEqual([[525, 459], [525, 525], [633, 420], [713, 713], [240, 240], [240, 240]])
})
test("a short page keeps the base, a long one grows once, one that is longer than that scrolls", () => {
  expect([shows(() => 250).seen, shows((v) => Math.max(v, 250)).seen, shows(() => 600).seen, shows(() => 3000).seen]).toEqual([[459], [459], [459, 600], [459, 713]])
  expect(shows(() => 300, shows(() => 600).h).seen).toEqual([600])        // it does not get lower
  expect(shows(() => 680, shows(() => 600).h).seen).toEqual([600, 680])
})
test("a page made for one screen stays still, with margins or without, and grows when something new is in it", () => {
  const margins = shows((v) => v + 16)
  expect([shows((v) => v).seen, margins.seen, shows((v) => Math.ceil(v * 1.2)).seen, shows((v) => v + 2000).seen]).toEqual([[459], [459], [459], [459, 713]])
  expect([shows((v) => v + 10, margins.h).seen, shows((v) => Math.max(v + 16, 600), margins.h).seen[0]]).toEqual([[459], 459])
  expect(shows(() => 600, margins.h).seen).toEqual([459, 600])
  expect(shows((v) => Math.round(v / 2) + 300).seen.at(-1)).toBeGreaterThan(590)        // half a screen and more: where the two meet
  // it takes the new height only after it has said that it fits: once by that little, and no further
  let late = heard(heard(startOf(DESK), 479, 459), 479, 479)
  expect([shownOf(late), shows((v) => Math.max(v, 463)).seen]).toEqual([479, [459]])
  for (let i = 0; i < 5; i++) late = heard(late, late.at + 20, late.at)
  expect([shownOf(late), shows(() => 700, late).seen]).toEqual([479, [479, 700]])
  expect(heard(startOf(DESK), 900, 240)).toEqual(startOf(DESK))        // said of another height
})
test("a drawing keeps its shape between the two limits", () => {
  const of = (tag: string): number => { const s: Sizes = sizesOf({ width: 734, tall: 950, svg: svgOf(tag) }); return s.base }
  expect([of('<svg viewBox="0 0 80 40"><g/></svg>'), of('<svg viewBox="0 0 1200 200"/>'), of('<svg viewBox="0,0,400,1200"/>'), of('<svg width="400" height="300"/>'), of('<svg width="24" height="24" viewBox="0 0 24 24"/>'), of("<svg><g/></svg>")]).toEqual([383, 240, 713, 332, 240, 459])
  expect([svgOf('<?xml version="1.0"?><!-- a --><svg id="x>y" width="3">')!, svgOf("<div><svg/></div>")]).toEqual(['<svg id="x>y" width="3">', undefined])
  expect([frameDoc("<svg ><g/></svg>", false).includes("scrollHeight"), frameDoc("<p>", false).includes("scrollHeight")]).toEqual([false, true])
})
