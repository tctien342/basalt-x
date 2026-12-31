import { expect, test } from "bun:test"
import { MEASURED, measuredLine, RUN } from "../measured"

test("a figure is told with its day and pack, and not on another pack", () => {
  const lines = { ...MEASURED, faster: "code +18%.", fast: null }
  expect(measuredLine("faster", RUN.pack, lines)).toBe(`Measured ${RUN.date} on ${RUN.pack}, release ${RUN.engine}: code +18%.`)
  expect(measuredLine("faster", undefined, lines)).toContain(RUN.pack)
  expect(measuredLine("faster", "Another pack", lines)).toBe("Not measured on this pack (Another pack).")
  expect(measuredLine("fast", RUN.pack, lines)).toBe("Not measured yet.")
})
