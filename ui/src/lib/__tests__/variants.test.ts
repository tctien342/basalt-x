/**
 * Port of serve/tests/test_web_variants.cjs: every assertion the vanilla suite
 * pins for `variantParts`, unchanged.
 */
import { describe, expect, it } from "bun:test"

import { variantLabel, variantParts } from "@/lib/variants"

const split = (model: string, base?: string) => variantParts(model, base)

describe("variantParts (port of test_web_variants.cjs)", () => {
  const FN = "qwen3.8-flash-next"

  it("Flash-Next: a base without -base is its own stem (default)", () => {
    expect(split(FN, FN)).toEqual({ name: "default", parts: ["default"], tag: "", ctx: "" })
  })

  it("Flash-Next: variant aliases split off the stem", () => {
    expect(split(`${FN}-uncen`, FN)).toEqual({ name: "uncen", parts: ["uncen"], tag: "", ctx: "" })
  })

  it("Flash-Next: a trailing context suffix becomes its own Context badge", () => {
    expect(split(`${FN}-512k`, FN)).toEqual({ name: "default", parts: ["default"], tag: "", ctx: "512k" })
    expect(split(`${FN}-uncen-512k`, FN)).toEqual({ name: "uncen", parts: ["uncen"], tag: "", ctx: "512k" })
  })

  it("ids outside the stem keep their whole name", () => {
    expect(split("other-model", FN)).toEqual({ name: "other-model", parts: ["other-model"], tag: "", ctx: "" })
  })

  it("Qwen4 aliases split exactly as before", () => {
    const Q4 = "qwen4-35b-base"
    expect(split("qwen4-35b-uncen-writer:looped", Q4)).toEqual({
      name: "uncen-writer",
      parts: ["uncen", "writer"],
      tag: "looped",
      ctx: "",
    })
    expect(split(Q4, Q4)).toEqual({ name: "base", parts: ["base"], tag: "", ctx: "" })
    expect(split("qwen4", Q4)).toEqual({ name: "qwen4", parts: ["qwen4"], tag: "", ctx: "" })
    expect(split("qwen4-35b-base:looped", Q4)).toEqual({ name: "base", parts: ["base"], tag: "looped", ctx: "" })
  })

  it("no engine model yet: the id as it is", () => {
    expect(split("qwen4-35b-multi", undefined)).toEqual({
      name: "qwen4-35b-multi",
      parts: ["qwen4-35b-multi"],
      tag: "",
      ctx: "",
    })
  })
})

describe("variantLabel", () => {
  it("joins parts, context and tag with middots", () => {
    expect(variantLabel("qwen4-35b-uncen-writer:looped", "qwen4-35b-base")).toBe("uncen · writer · looped")
    expect(variantLabel("qwen3.8-flash-next-uncen-512k", "qwen3.8-flash-next")).toBe("uncen · 512k")
  })
})
