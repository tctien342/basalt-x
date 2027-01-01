import { expect, test } from "bun:test"
import { MEASURED, measuredLine, RUN, SHORT, withShort } from "../measured"

test("a figure is told with its day and pack, and not on another pack", () => {
  const lines = { ...MEASURED, faster: "code +18%.", fast: null }
  expect(measuredLine("faster", RUN.pack, lines)).toBe(`Measured ${RUN.date} on ${RUN.pack}, release ${RUN.engine}: code +18%.`)
  expect(measuredLine("faster", undefined, lines)).toContain(RUN.pack)
  expect(measuredLine("faster", "Another pack", lines)).toBe("Not measured on this pack (Another pack).")
  expect(measuredLine("fast", RUN.pack, lines)).toBe("Not measured yet.")
})

test("a choice says in short what it gave before it is made, and both lists know the same figures", () => {
  expect(withShort("prior-medium", RUN.pack, "More.")).toBe("No gain found with one chat, +26% with four. More.")
  expect(withShort("list", RUN.pack, "More.")).toBe("Speed not measured. More.")
  expect(withShort("prior-medium", "Another pack", "More.")).toBe("Speed not measured on this pack. More.")
  for (const k of Object.keys(MEASURED) as (keyof typeof MEASURED)[]) if (k !== "list-code-reads-all") expect([k, SHORT[k] === null]).toEqual([k, MEASURED[k] === null])
})
