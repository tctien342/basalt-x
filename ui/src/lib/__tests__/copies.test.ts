import { expect, test } from "bun:test"

import type { ExpertCopies } from "@/api/types"
import { copiesASecond, copiesNote, copiesState, copyHits } from "../copies"

const GIB = 1024 ** 3
const c = (over: Partial<ExpertCopies> = {}): ExpertCopies => ({ held: 8, room: 8, target: 8, experts: 32, bytes: GIB, linked: 0, loading: 0, loaded: 8, missed: 0, allowed: 0, used: 0, read_missed: 0, read_used: 0, ...over })
const none = { missed: 0, allowed: 0, used: 0, read_missed: 0, read_used: 0, seconds: 5 }

test("a hit rate is of what was allowed to come from a copy, and there is none when nothing was asked", () => {
  const h = copyHits({ missed: 1000, allowed: 400, used: 300, read_missed: 100, read_used: 20 })
  expect([h.write.rate, h.read.rate, h.all.rate]).toEqual([0.75, 0.2, 0.64])
  expect(copyHits({ ...none, missed: 1000 }).write.rate).toBeNull()
  expect(copyHits({ ...none, allowed: 10 }).write.rate).toBe(0)          // asked for and never there: that is a rate
})
test("the note says now, since the start or not used, never a rate of nothing", () => {
  expect(copiesNote(c({ missed: 50 }), null)).toBe("Not used yet")
  expect(copiesNote(c({ allowed: 100, used: 60 }), none)).toBe("60% hits since the start")
  expect(copiesNote(c({ allowed: 100, used: 60 }), { ...none, allowed: 10, used: 9 })).toBe("90% hits now")
  expect([copiesASecond(null), copiesASecond({ ...none, used: 10, read_used: 5 })]).toEqual([0, 3])
})
test("the state of the store: on its way to a size, reading, filling, full, none", () => {
  expect(copiesState(c({ target: 24, room: 12 }))).toBe("Growing to 24.0 GiB, 12.0 GiB so far")
  expect(copiesState(c({ target: 0 }))).toBe("Shrinking to 0 KiB, 8.0 GiB left")
  expect(copiesState(c({ held: 4, loading: 1 }))).toBe("Reading 1 copy from the disk")
  expect(copiesState(c({ held: 4 }))).toBe("Fills up as experts are missed")
  expect(copiesState(c())).toMatch(/^Full/)
  expect(copiesState(c({ held: 0, room: 0, target: 0 }))).toMatch(/^No memory/)
})
