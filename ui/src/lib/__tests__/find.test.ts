import { expect, test } from "bun:test"

import { finder } from "../find"

test("case and marks make no difference, every word has to be there, in any order and any text", () => {
  const row = ["Tiếng Việt tự nhiên", "Đọc và viết thư", null, false, undefined, "m-writer"] as const
  for (const q of ["", "  ", "tieng viet", "TIẾNG", "việt tiếng", "doc thu", "writer tieng", "đọc"]) expect([q, finder(q)(row)]).toEqual([q, true])
  for (const q of ["tieng anh", "trader", "tieng viet x"]) expect([q, finder(q)(row)]).toEqual([q, false])
})
