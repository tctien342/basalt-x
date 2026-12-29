import { expect, test } from "bun:test"

import { paced } from "@/lib/paced"

const wait = (ms: number) => new Promise((done) => setTimeout(done, ms))

test("many asks are one draw, and a slow draw is followed by a longer rest", async () => {
  let drawn = 0, slow = 0
  const p = paced(() => { drawn++; const end = performance.now() + slow; while (performance.now() < end); }, 10)
  for (let i = 0; i < 1000; i++) p.ask()
  expect(drawn).toBe(0)
  await wait(40)
  expect(drawn).toBe(1)
  slow = 60
  p.ask(); p.flush()
  expect(drawn).toBe(2)
  await wait(5)
  p.ask()
  await wait(60)
  expect(drawn).toBe(2)          // it rests for 120 ms
  await wait(120)
  expect(drawn).toBe(3)
  p.flush()                      // nothing waits
  p.ask(); p.stop(); await wait(200)
  expect(drawn).toBe(3)
})
