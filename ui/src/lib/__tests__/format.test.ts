import { expect, test } from "bun:test"

import { aliasName, ago, bytes, duration, percent, tokens } from "../format"

test("tokens shorten without a jump at the edges", () => {
  expect([940, 8200, 99_949, 99_950, 262_144, 999_499, 999_500, 2_097_152, 576_600_000, 1.2e9].map(tokens)).toEqual(["940", "8.2K", "99.9K", "100K", "262K", "999K", "1M", "2.1M", "576.6M", "1.2B"])
})
test("a missing value is a dash, not zero", () => {
  expect([tokens(null), bytes(undefined), duration(NaN), percent(1, 0), ago(null)]).toEqual(["–", "–", "–", "–", "–"])
})
test("durations", () => {
  expect([0.42, 12.44, 60, 185, 7800, 180_000].map(duration)).toEqual(["0.42 s", "12.4 s", "1 min", "3 min 5 s", "2 h 10 min", "2 d 2 h"])
})
test("an alias loses the model family, a foreign name stays whole", () => {
  expect(aliasName("qwen4-35b-opencode-uncen", "qwen4-35b-base")).toBe("opencode-uncen")
  expect(aliasName("qwen4-35b-base", "qwen4-35b-base")).toBe("base")
  expect(aliasName("other-model", "qwen4-35b-base")).toBe("other-model")
  expect(aliasName("m", "m")).toBe("m")
  expect(aliasName("qwen3.8-flash-next-uncen", "qwen3.8-flash-next")).toBe("uncen")
  expect(aliasName("qwen3.8-flash-next", "qwen3.8-flash-next")).toBe("qwen3.8-flash-next")
})
