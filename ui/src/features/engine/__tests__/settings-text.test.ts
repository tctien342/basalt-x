/** Every field the server can list has its words. */
import { readFileSync } from "node:fs"
import { expect, test } from "bun:test"
import { Glob } from "bun"

import { MEASURED, NOT_MEASURED } from "../settings-measured"
import { SETTING_TEXT } from "../settings-text"

const ROOT = new URL("../../../../../", import.meta.url).pathname
const read = (p: string) => readFileSync(ROOT + p, "utf8")

/** The start words of the production config (2026-12-26); its live fields are read from the sources below. */
const STARTED_WITH = ("ple-io ple-row-cache vram-reserve-mib conversation-cache-prefault-mib rope-scaling cpu-node-share q2-cache-gib decision-batch decision-cap vision gpu gpu-mode " +
  "lora-lazy grammar spec mtp-window drafter target-k-last-layer-num exp embed-batch embed-cap kv-resident prompt-cache kv-pool-cells kv max-context " +
  "max-running lora-r-cap lora-arena-mib loop-depth").split(" ")
const SWITCHES = ("window_rows loan_async_any defer_room loan_takeover own_headroom_alone_mib stage_cells split_min ovl_beside ovl_prio park_pool_keep " +
  "beside_cap dual_peer slot_sparse pd_alone").split(" ")

/** Not those of the device guard, which sets them itself. */
function live(): string[] {
  const files = [...new Glob("src/**/settings.cpp").scanSync(ROOT)]
  return files.flatMap((f) => [...read(f).matchAll(/\.key = "([a-z0-9-]+)"(?!, \.group = "guard")/g)].map((m) => m[1]))
}
function bridge(): string[] {
  const py = read("serve/engine_settings.py"), named = (what: RegExp) => [...(what.exec(py)?.[1] ?? "").matchAll(/"([a-z0-9-]+)"(?=:|,|\)|$)/g)].map((m) => m[1])
  const start = [...(/START_GROUPS = \{([^}]*)\}/.exec(py)?.[1] ?? "").matchAll(/"([a-z0-9-]+)":/g)].map((m) => m[1])
  // two of them may stand there by the name of their own list
  return [...named(/BRIDGE_KEYS = (\([^)]*\))/), ...named(/\nDECISION_KEY = ("[^"]*")/), ...named(/\nKNOWLEDGE = \{([^]*?)\)\}\n/), ...named(/\nLOOP = \{([^]*?)\)\}\n/), ...start]
}

test("every field has a readable label and a full explanation", () => {
  const engine = live(), own = bridge()
  expect([engine.length > 15, own.includes("notes-dream-idle-min"), own.includes("lora-r-cap"), own.includes("loop-auto")]).toEqual([true, true, true, true])
  const missing = [...new Set([...engine, ...own, ...STARTED_WITH])].filter((key) => {
    const t = SETTING_TEXT[key]
    const values = t && ((t.more && t.less) || Object.keys(t.choices ?? {}).length > 1 || t.switches || t.read)
    return !(t && t.label !== key && t.line && t.cost && t.when && values && (!STARTED_WITH.includes(key) || t.own))
  })
  expect(missing).toEqual([])
  expect(SWITCHES.filter((k) => !SETTING_TEXT.exp.switches?.[k])).toEqual([])
})

test("every setting and switch says what was measured, or that nothing was", () => {
  const keys = [...Object.keys(SETTING_TEXT), ...Object.keys(SETTING_TEXT.exp.switches!)]
  expect(Object.keys(MEASURED).sort()).toEqual([...keys].sort())
  const wrong = Object.entries(MEASURED).filter(([, m]) => m !== NOT_MEASURED && !(m.result && m.setup && /^\d{1,2} (Oct|Nov|Dec|Jan)$/.test(m.date)))
  expect(wrong).toEqual([])
  // Of another model only when the visible line says so.
  expect(Object.entries(MEASURED).filter(([, m]) => m !== NOT_MEASURED && m.setup.startsWith("Qwen4") !== (m.old === "another model")).map(([k]) => k)).toEqual([])
})
