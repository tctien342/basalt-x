/**
 * The model-control ports (plan Task 8): every branch of topbar.js's rowView,
 * settle, view, rig and shareData that the vanilla bar had, pinned here so
 * ModelMenu.tsx stays markup.
 */
import { describe, expect, it } from "bun:test"

import {
  barView,
  bestRead,
  buildOf,
  controlPathFor,
  kt,
  readOf,
  realRead,
  readRate,
  rigOf,
  rowBusy,
  rowView,
  rowWord,
  settleTook,
  shareDataOf,
  shortCpu,
  shortGpu,
  type PendingControl,
  type StateFrame,
  type StateModel,
} from "@/features/console/modelControls"

const model = (over: Partial<StateModel> & { id: string }): StateModel => ({
  status: { value: "unloaded" },
  ...over,
})

const frame = (over: Record<string, unknown> = {}): StateFrame =>
  ({
    engine: {},
    live: {},
    requests: [],
    best: {},
    models: [],
    ...over,
  }) as unknown as StateFrame

describe("string helpers", () => {
  it("shortens GPU and CPU names and context lengths like the bar", () => {
    expect(shortGpu("NVIDIA GeForce RTX 4090")).toBe("RTX 4090")
    expect(shortGpu("GeForce RTX 3090")).toBe("RTX 3090")
    expect(shortCpu("AMD Ryzen 9 5950X 16-Core Processor")).toBe("AMD Ryzen 9 5950X")
    expect(shortCpu("Intel(R) Xeon(R) CPU @ 2.10GHz")).toBe("Intel Xeon")
    expect(kt(32768)).toBe("32k")
    expect(kt(1048576)).toBe("1M")
    expect(kt(512)).toBe("512")
  })

  it("buildOf joins version and known commit only", () => {
    expect(buildOf({ version: "0.7.2", commit: "4503d9a78a" })).toBe("v0.7.2 · 4503d9a78a")
    expect(buildOf({ version: "v0.7.2", commit: "unknown" })).toBe("v0.7.2")
    expect(buildOf({})).toBe("")
  })
})

describe("read rules", () => {
  const req = (over: Record<string, unknown>) => ({ prompt_tokens: 1000, reused: 200, prompt_ms: 1000, ...over })

  it("readOf/realRead/readRate gate on the 512-token minimum", () => {
    expect(readOf(req({}))).toBe(800)
    expect(realRead(req({}))).toBe(true)
    expect(realRead(req({ reused: 900 }))).toBe(false) // under MIN_READ
    expect(realRead(req({ prompt_ms: 0 }))).toBe(false)
    expect(readRate(req({}))).toBeCloseTo(800) // 800 new tokens in 1 s
  })

  it("bestRead prefers the server's best prefill, else the fastest real read", () => {
    const pre = { tok_s: 999, id: "srv" }
    expect(bestRead({ prefill: pre }, [])).toBe(pre)
    const listed = [req({ id: "a", time: 1 }), req({ id: "b", time: 2, prompt_ms: 500 })]
    const best = bestRead({}, listed)
    expect(best?.id).toBe("b") // 800/0.5s beats 800/1s
    expect(best?.recent).toBe(true)
    expect(bestRead({}, [req({ id: "x", reused: 999 })])).toBeNull()
  })
})

describe("rowView", () => {
  it("a loaded model offers Unload (on) and Sleep", () => {
    const r = rowView(model({ id: "a", status: { value: "loaded" } }), {})
    expect(r.power).toMatchObject({ act: "unrow", on: true, off: false, title: "Unload" })
    expect(r.sleep).toMatchObject({ act: "rsleep", on: false, off: false, title: "Sleep" })
  })

  it("an asleep model offers Wake (on); Load for unloaded", () => {
    const asleep = rowView(model({ id: "a", status: { value: "loaded" }, asleep: true }), {})
    expect(asleep.sleep).toMatchObject({ act: "rwake", on: true, title: "Wake up" })
    const unloaded = rowView(model({ id: "a", status: { value: "unloaded" } }), {})
    expect(unloaded.power).toMatchObject({ act: "rload", on: false, off: false, title: "Load" })
    expect(unloaded.sleep.off).toBe(true) // sleep is off while not loaded
  })

  it("a running model disables both icons with the reason", () => {
    const m = model({ id: "a", status: { value: "loaded" }, running: 1 })
    const r = rowView(m, { busy: false })
    expect(r.power).toMatchObject({ off: true, title: "A request is running or queued" })
    expect(r.sleep).toMatchObject({ off: true, title: "A request is running or queued" })
    expect(rowBusy(m, {})).toBe(true)
    expect(rowBusy(model({ id: "a", status: { value: "loaded" } }), { state: "generating", model: "a" })).toBe(true)
  })

  it("a failed model with no error still loads; loading says Loading", () => {
    expect(rowView(model({ id: "a", status: { value: "failed", error: null } }), {}).power.off).toBe(false)
    expect(rowView(model({ id: "a", status: { value: "failed", error: "oom" } }), {}).power.off).toBe(true)
    expect(rowView(model({ id: "a", status: { value: "loading" } }), {}).power.title).toBe("Loading")
  })

  it("a pending control names the action in flight", () => {
    const pending: PendingControl = { path: "v1/unload", id: "a", ok: false }
    const r = rowView(model({ id: "a", status: { value: "loaded" } }), { pending })
    expect(r.power.title).toBe("Unloading…")
    const other = rowView(model({ id: "b", status: { value: "loaded" } }), { pending })
    expect(other.power.title).toBe("Unload")
  })

  it("held (any control in flight) turns every icon off", () => {
    const r = rowView(model({ id: "a", status: { value: "loaded" } }), { busy: true })
    expect(r.power.off).toBe(true)
    expect(r.sleep.off).toBe(true)
  })

  it("rowWord reads the status words", () => {
    expect(rowWord(model({ id: "a", status: { value: "loaded" } }))).toBe("Loaded")
    expect(rowWord(model({ id: "a", status: { value: "loaded" }, asleep: true }))).toBe("Asleep")
    expect(rowWord(model({ id: "a", status: { value: "starting" } }))).toBe("Checking")
    expect(rowWord(model({ id: "a", status: { value: "unloaded" } }))).toBe("Load")
  })

  it("controlPathFor routes the row icons; parked wakes through a load", () => {
    expect(controlPathFor("unrow", model({ id: "a" }))).toBe("v1/unload")
    expect(controlPathFor("rload", model({ id: "a" }))).toBe("v1/load")
    expect(controlPathFor("rsleep", model({ id: "a" }))).toBe("sleep")
    expect(controlPathFor("rwake", model({ id: "a" }))).toBe("wake")
    expect(controlPathFor("rwake", model({ id: "a", parked_mib: 512 }))).toBe("v1/load")
  })
})

describe("settleTook", () => {
  it("matches the vanilla settle rules per path", () => {
    const p = (path: PendingControl["path"]): PendingControl => ({ path, id: "a", ok: false })
    expect(settleTook(p("v1/unload"), [model({ id: "a", status: { value: "loading" } })])).toBe(true)
    expect(settleTook(p("v1/unload"), [model({ id: "a", status: { value: "loaded" } })])).toBe(false)
    expect(settleTook(p("sleep"), [model({ id: "a", status: { value: "loaded" }, asleep: true })])).toBe(true)
    expect(settleTook(p("sleep"), [model({ id: "a", status: { value: "loaded" } })])).toBe(false)
    expect(settleTook(p("wake"), [model({ id: "a", status: { value: "loaded" }, asleep: false })])).toBe(true)
    expect(settleTook(p("wake"), [model({ id: "a", status: { value: "loaded" }, asleep: true })])).toBe(false)
    expect(settleTook(p("v1/load"), [model({ id: "a", status: { value: "loading" } })])).toBe(true)
    expect(settleTook(p("v1/load"), [model({ id: "a", status: { value: "loaded" }, asleep: false })])).toBe(true)
    expect(settleTook(p("v1/load"), [model({ id: "a", status: { value: "loaded" }, asleep: true })])).toBe(false)
  })
})

describe("barView", () => {
  it("no frame: locked / offline / connecting words", () => {
    expect(barView({ frame: null, locked: true, seen: true, now: 0 })).toMatchObject({
      off: true,
      word: "Locked",
      s: "offline",
    })
    expect(barView({ frame: null, locked: false, seen: true, now: 0 })).toMatchObject({
      off: true,
      word: "Offline",
    })
    expect(barView({ frame: null, locked: false, seen: false, now: 0 })).toMatchObject({
      off: true,
      word: "Connecting",
      s: "idle",
    })
  })

  it("the word tracks loading, waking, checking, asleep and ready", () => {
    expect(
      barView({ frame: frame({ live: { state: "loading", load: { kind: "weights", percent: 42 } } }), locked: false, seen: true, now: 0 }),
    ).toMatchObject({ word: "42%", s: "loading" })
    expect(
      barView({ frame: frame({ live: { state: "loading", load: { kind: "wake" } } }), locked: false, seen: true, now: 0 }),
    ).toMatchObject({ word: "Waking up", s: "loading" })
    expect(
      barView({ frame: frame({ startup: { state: "starting", checked: 1, total: 4 } }), locked: false, seen: true, now: 0 }),
    ).toMatchObject({ word: "Checking", tip: "Checking models · 1 of 4" })
    expect(
      barView({
        frame: frame({ live: { state: "asleep" }, models: [model({ id: "a", status: { value: "loaded" }, asleep: true })] }),
        locked: false,
        seen: true,
        now: 0,
      }),
    ).toMatchObject({ word: "Asleep", s: "idle", icon: "zzz" })
    expect(
      barView({
        frame: frame({
          engine: { model: "shown" },
          models: [model({ id: "a", status: { value: "loaded" } })],
        }),
        locked: false,
        seen: true,
        now: 0,
      }),
    ).toMatchObject({ word: "Ready", s: "online", icon: "ready", name: "shown", count: 0 })
  })

  it("two or more loaded models: the bar counts them instead of naming one", () => {
    const v = barView({
      frame: frame({
        engine: { model: "shown" },
        models: [
          model({ id: "a", status: { value: "loaded" } }),
          model({ id: "b", status: { value: "loaded" } }),
        ],
      }),
      locked: false,
      seen: true,
      now: 0,
    })
    expect(v.name).toBe("2 models loaded")
  })

  it("a pending load or a failed post owns the word; failures expire", () => {
    const f = frame({ models: [model({ id: "a", status: { value: "loading" } })] })
    expect(barView({ frame: f, locked: false, seen: true, pending: { path: "v1/load", id: "a", ok: false }, now: 0 })).toMatchObject({
      word: "Loading",
      s: "loading",
    })
    const failed = barView({
      frame: frame({ models: [model({ id: "a", status: { value: "loaded" } })] }),
      locked: false,
      seen: true,
      failed: { path: "sleep", message: "boom", until: 1000 },
      now: 500,
    })
    expect(failed).toMatchObject({ word: "Sleep failed", s: "offline", tip: "Sleep failed: boom" })
    expect(
      barView({
        frame: frame({ models: [model({ id: "a", status: { value: "loaded" } })] }),
        locked: false,
        seen: true,
        failed: { path: "sleep", message: "boom", until: 1000 },
        now: 1500,
      }).word,
    ).toBe("Ready") // the failure expires and the bar returns to its state
  })

  it("the badge counts active slots; the Requests count rides the frame", () => {
    const v = barView({
      frame: frame({ live: { slots: { active: 3 } }, models: [model({ id: "a", status: { value: "loaded" } })] }),
      locked: false,
      seen: true,
      now: 0,
    })
    expect(v.count).toBe(3)
  })
})

describe("rigOf / shareDataOf", () => {
  const rigFrame = frame({
    engine: { model: "shown", version: "1.2.3", commit: "abc123" },
    hardware_static: { gpus: [{ name: "NVIDIA RTX 4090" }, { name: "NVIDIA RTX 3090" }], cpu_name: "AMD Ryzen 9 5950X 16-Core Processor" },
    hardware: { ram_total: 32 * 1024 ** 3 },
    live: { state: "idle" },
    models: [model({ id: "m", status: { value: "loaded" } })],
  })

  it("rigOf reports the loaded model, the hardware and busy", () => {
    expect(rigOf(rigFrame)).toEqual({
      model: "m",
      ready: true,
      busy: false,
      gpu: "RTX 4090 + RTX 3090",
      cpu: "AMD Ryzen 9 5950X  /  32 GB RAM",
      build: "v1.2.3 · abc123",
    })
    expect(rigOf(frame({ live: { state: "reading" }, models: [model({ id: "m", status: { value: "loaded" } })] })).busy).toBe(true)
    expect(rigOf(null)).toMatchObject({ model: "", ready: false })
  })

  it("shareDataOf needs a measured speed; rounds to whole tok/s", () => {
    expect(shareDataOf(null)).toBeNull()
    expect(shareDataOf(frame({ live: {}, best: {} }))).toBeNull()
    const withBest = frame({
      engine: { model: "shown" },
      live: { state: "idle" },
      best: { decode: { tok_s: 139.6 } },
      models: [model({ id: "m", status: { value: "loaded" } })],
    })
    const d = shareDataOf(withBest)
    expect(d).not.toBeNull()
    expect(d?.dec).toBe(140)
    expect(d?.pre).toBeNull()
    expect(d?.model).toBe("shown")
  })
})