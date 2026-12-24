import { expect, test } from "bun:test"

import { paramDraft } from "../domain"
import { driftOf, fromCode, intoCode, signatureOf } from "../signature"

const read = (args: string) => signatureOf(`import re\n\ndef run(${args}) -> str:\n    return ""\n`)!
const p = (name: string, over: object = {}) => paramDraft({ name, ...over })

test("reads names, types and defaults out of def run", () => {
  expect(read("path: str, depth: int = 1").args).toEqual([{ name: "path", type: "string", choices: null, optional: false }, { name: "depth", type: "integer", choices: null, optional: true }])
  expect(read('a, b=2, c=1.5, d=True, e="x, y)", f=None').args.map((a) => [a.name, a.type, a.optional])).toEqual([["a", null, false], ["b", "integer", true], ["c", "number", true], ["d", "boolean", true], ["e", "string", true], ["f", null, true]])
  expect(read("a: str | None = None, b: Optional[float] = None, c: dict[str, int] = {}").args.map((a) => a.type)).toEqual(["string", "number", null])
  expect(read('unit: Literal["C", "F"] = "C", n: Literal[1, 2] = 1').args.map((a) => [a.type, a.choices])).toEqual([["string", ["C", "F"]], ["integer", ["1", "2"]]])
  expect(read("\n    a: str,  # the first, (really)\n    *,\n    b: bool = False,\n").args.map((a) => a.name)).toEqual(["a", "b"])
  expect([read("").args, signatureOf("def run(a"), signatureOf("def other(a): pass")]).toEqual([[], null, null])
})

test("says where a call would fail, and what is only out of the model's reach", () => {
  const sig = read("a: str, b: int, c: int = 1")
  expect(driftOf(sig, [p("a"), p("b", { type: "integer" }), p("c", { type: "integer", required: false })])).toEqual([])
  expect(driftOf(sig, [p("a", { required: false }), p("b"), p("x")]).map((d) => d.wrong)).toEqual([true, true, false, true])
  expect(driftOf(read("**given"), [p("a")])).toEqual([])
  expect(driftOf(read("a"), [p("a", { type: "integer" })])).toEqual([])          // the code does not say what it is
})

test("the list taken from the code fits it, and keeps what was said", () => {
  const sig = read('a: str, b: int = 2, unit: Literal["C", "F"] = "C"'), list = fromCode(sig, [p("b", { type: "integer", about: "how many", required: false, choices: [1, 2] }), p("gone")])
  expect(driftOf(sig, list)).toEqual([])
  expect(list.map((x) => [x.name, x.type, x.required, x.about, x.choices])).toEqual([["a", "string", true, "", ""], ["b", "integer", false, "how many", "1, 2"], ["unit", "string", false, "", "C, F"]])
})

test("parameters written into the code leave the rest of it as it is", () => {
  const code = "def run(a: str, b=1, *, c=2, **more):\n    return a\n", plain = code.replace(", **more", "")
  const list = [p("a"), p("need", { type: "integer" }), p("maybe", { type: "boolean", required: false })]
  const now = intoCode(plain, signatureOf(plain)!, list)
  expect(now).toBe("def run(need: int, a: str, b=1, maybe: bool | None = None, *, c=2):\n    return a\n")
  expect(driftOf(signatureOf(now), list).filter((d) => d.wrong)).toEqual([])
  expect(intoCode("def run():\n    return 1\n", signatureOf("def run():\n    return 1\n")!, [p("a")])).toBe("def run(a: str):\n    return 1\n")
})
