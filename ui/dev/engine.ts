/**
 * An engine and a trainer made up for the development page: every answer the Overview reads, as the server would send it,
 * as a function of the seconds since the page was opened. Nothing here is a measurement.
 */
import type { GuardDevice } from "../src/api/types"
export type Play = "idle" | "chat" | "experts" | "lora" | "pack" | "beside"
/** Where in the run the page opens. `cycle`: beside a chat, card 1 goes to the training and back, again and again. */
export type At = "start" | "run" | "late" | "paused" | "back" | "cycle" | "end" | "failed" | "stopped"

const GIB = 1024 ** 3, NAMES = ["Strata bridge", "expert arena", "slot lease", "Nora table", "deep sleep", "prefix store", "lifeline", "credit gate", "curator", "dream window", "wire trace", "park floor",
  "Vela driver", "Orin queue", "basalt-bench", "health probe", "tier map", "ghost slot", "commit seal", "warm pool", "Kestrel mode", "drift guard", "rope anchor", "shard ledger", "pack ledger", "lane clock",
  "Tamsin index", "cold stage", "token purse", "seat rule", "split brain test", "mirror port", "quiet hours", "answer gate", "relay box", "copper path"].flatMap((n, _, all) => Array.from({ length: Math.ceil(300 / all.length) }, (_, i) => (i ? `${n} ${i + 1}` : n)))
const noise = (n: number) => { const x = Math.sin(n * 127.1) * 43758.5453; return x - Math.floor(x) }

/** The whole state at `t` seconds. A LoRA makes a step every 3 s here and a pack a round every 7 s, so that there is something to see. */
export function world(play: Play, at: At, t: number) {
  const training = play === "lora" || play === "pack" || play === "beside", pack = play === "pack" || play === "beside"
  const total = pack ? 41 : 168, each = pack ? 7 : 3, from = at === "start" ? -10 / each : at === "late" ? total * 0.72 : at === "end" ? (pack ? 24 : total - 2) : pack ? 9 : 58
  const over = t > 5 && (at === "end" || at === "failed" || at === "stopped")
  const turn = t % 30, card = play !== "beside" ? null : at === "paused" ? "engine" : at === "back" ? "returning" : at === "cycle" ? (turn < 8 ? "engine" : turn < 22 ? "lent" : "returning") : "lent"
  const rest = card === "engine" || card === "returning"
  const run = over ? 5 : at === "cycle" ? Math.floor(t / 30) * 14 + Math.min(14, Math.max(0, turn - 8)) : rest ? 0 : t
  const step = Math.max(0, Math.min(total, Math.floor(from + run / each))), loading = step === 0

  // when a name is learnt, and one that opens again for two rounds
  const names = NAMES.map((name, i) => {
    const when = 4 + Math.floor(noise(i + 3) * 20), learnt = at === "end" && over ? true : step >= when && !(i % 11 === 5 && step >= when + 3 && step < when + 5)
    return { name, learnt, weak: i % 9 === 7, passes: Math.min(step, when), loss: learnt ? 0.02 + noise(i) * 0.05 : 0.3 + 2.4 * Math.exp(-step / (when * 0.7)) * (0.8 + noise(i) * 0.4), texts: 8 }
  })
  const learnt = names.filter((n) => n.learnt).length
  const lossAt = (s: number) => pack ? names.reduce((sum, _, i) => sum + 0.04 + 2.6 * Math.exp(-s / (5 + noise(i + 3) * 9)), 0) / names.length : 1.12 + 1.05 * Math.exp(-s / 42) + (noise(s) - 0.5) * 0.22
  const metrics = { train: Array.from({ length: step }, (_, s) => [s + 1, lossAt(s + 1), 1e-4, 1]), eval: pack ? [] : Array.from({ length: Math.floor(step / 25) }, (_, i) => [(i + 1) * 25, 1.2 + 1.0 * Math.exp(-(i + 1) * 25 / 48)]) }
  const state = !over ? (rest ? "paused" : "running") : at === "failed" ? "failed" : at === "stopped" ? "stopped" : "done"
  const tokens = 84_000, inRound = Math.max(0, Math.min(1, from + run / each - step)), two = play === "pack", speed = pack ? (two ? 323 : 152) : 131.4
  const eta = pack ? ((total - step - inRound) * tokens) / speed : (total - step) * 37
  const ofPack = pack ? { cards: two ? 2 : 1, round: { done: Math.floor(inRound * tokens), all: tokens } } : {}
  const progress = loading ? (pack && t > 3 ? { step: 0, total, tok_s: speed, eta_s: eta, ...ofPack } : {}) : { step, total, epoch: step / 56, loss: lossAt(step), eval_loss: metrics.eval.at(-1)?.[1] ?? null, tok_s: speed, eta_s: eta, ...ofPack, ...(pack ? { names: { all: names.length, learnt } } : {}) }
  const why = state === "failed" ? "the loss is not a number any more, at step 61" : state === "stopped" ? "stopped" : state === "paused" ? "a request arrived" : null
  const job = { id: "job", name: pack ? "Basalt handbook" : "Vietnamese natural 3", about: "", state, progress, pack, versions: over ? 1 : 0, adapter: null, mode: "now", created: 1, updated: 2, why }
  const overview = {
    available: true, reason: null, runner: { state: !training || over ? "idle" : rest ? "waiting" : "training", job: training && !over ? "job" : null, why, ...(play === "beside" ? { card: over ? "engine" : card } : {}) },
    window: { start: "23:00", end: "07:00", tz: "Asia/Ho_Chi_Minh", enabled: true, idle_min: 10, ...(play === "beside" ? { on_request: at === "cycle" ? "pause" : "keep", resume_after_s: 60 } : {}) },
    jobs: training ? [job] : [], queue: [],
  }
  const detail = { ...job, config: { batch_tokens: 1024, grad_accum: 4 }, data: null, prompts: [], versions: [], log_tail: [], metrics, trainer: loading ? { phase: "loading" } : { phase: "training", ...progress, total_steps: total, ...(pack ? { names: { all: names.length, learnt, missed: [], weak: names.filter((n) => n.weak).map((n) => n.name), each: names } } : {}) } }

  const asleep = (play === "lora" || play === "pack") && !over, busy = play === "chat" || play === "experts" || (play === "beside" && !over)
  // five slots: a list, Auto, Auto that grows, a word that uses what it needs, and two LoRA adapters
  const round = (t + 3) % 24, kinds = [{ name: "Coding", kept: 256, of: 512 }, { name: "Auto", auto: true, kept: 256, of: 512 }, { name: "Auto", auto: true, kept: Math.min(384, 128 + 32 * Math.floor(Math.max(0, round - 6) / 2.5)), of: 512, least: 128, most: 512 },
    { kept: 512, of: 512, k: { least: 7, most: 16, mean: 9.2 + 1.6 * Math.sin(t / 2) } }]
  const alone = ["start", "late", "paused", "back", "cycle"].indexOf(at)   // `at` one of these: only that slot works
  const other = (i: number) => {
    if (alone >= 0 && alone !== i) return { id: i, n_ctx: 131072, is_processing: false, state: "idle", ctx_used: 0 }
    const reads = (i === 1 || i === 2) && round < 6
    return { id: i, n_ctx: 131072, is_processing: true, state: reads ? "prefill" : "decoding", model: ["code-lead", "assistant", "coordinator", "flash-next", "story-teller"][i], tok_s: reads ? null : 38 + 3 * i, generated: reads ? null : Math.floor(t * 38), prompt_tokens: 24000, prefill_done: reads ? 4000 * round : 24000, ctx_used: 24000, experts: kinds[i], loras: i === 4 ? ["old-letters", "vietnamese-natural-3"] : [] }
  }
  const asked = new URLSearchParams(globalThis.location?.search ?? "").get("tool")
  const slot = (i: number) => {
    const on = play === "chat" ? i < 2 : busy && i === 0, reads = play === "chat" && i === 1
    return { id: i, started: 1000 + i * 10, n_ctx: 131072, is_processing: on, state: on ? (reads ? "prefill" : "decoding") : "idle", model: "flash-next", tok_s: on && !reads ? 71 + 4 * Math.sin(t) : null, generated: on && !reads ? Math.floor(t * 71) : null, prompt_tokens: 24000, prefill_done: reads ? (t * 2300) % 24000 : 24000, ctx_used: on ? 38000 : i === 2 ? 12400 : 0, tool: on && !reads && asked ? { name: asked, calls: 1, s: t % 60 } : null }
  }
  const count = 576, tier = Array.from({ length: count }, (_, i) => (noise(i + 300) < 0.05 + 0.3 * noise(Math.floor(i / 36) + 70) ** 2 ? 2 : noise(i + 900) < 0.47 ? 0 : 1))   // some layers have more in RAM than others
  const line = (v: number, wave: number) => Array.from({ length: 60 }, (_, i) => Math.max(0, v + wave * Math.sin((t + i) / 3) + wave * (noise(Math.floor(t) + i) - 0.5)))
  const rate = busy ? (play === "chat" ? 74 : 43) : 0, load = training && !over ? [92, 88] : busy ? [64, 58] : [0, 0]
  const frame = {
    engine: { model: "flash-next", expert_slots: 10703, expert_slots_primary: 4676, expert_total: 10240, conversation_cache_mib: 32768 },
    live: { state: asleep ? "asleep" : busy ? "generating" : "idle", tok_s: rate, prefill_tok_s_mean: play === "chat" ? 2300 : 0, slots: { active: play === "chat" ? 2 : busy ? 1 : 0, total: 4 }, queued: 0 },
    slots: play === "experts" ? [0, 1, 2, 3, 4].map(other) : [0, 1, 2, 3].map(slot), gaps: null, totals: { prompt: 41_000_000, reused: 37_300_000 },
    sandboxes: Array.from({ length: Number(new URLSearchParams(globalThis.location?.search ?? "").get("boxes") ?? 0) }, (_, i) => ({ id: `b${i}`, tool: ["bash", "python", "read"][i % 3], ran: Math.floor(t / 4), running: i < 2 || (i < 4 && Math.floor(t / 5 + i) % 2 === 0), busy: i < 4, idle_s: i < 4 ? 0 : i * 40, started: i < 4 ? 1000 + (i % 2) * 10 : null })),
    requests: Array.from({ length: 9 }, (_, i) => ({ id: `r${i}`, model: "flash-next", prompt_tokens: 24000 + i * 3100, reused: 21000 + i * 2900, prompt_ms: 1500, output_tokens: 700 + i * 90, decode_tok_s: 78 - i, ttft_s: 1.2, time: Date.now() / 1000 - 700 - i * 340 })),
    experts_map: { total: 10240, tier, routed: Array(count).fill(90), recent: Array.from({ length: count }, (_, i) => (asleep ? 0 : noise(i + 40 + (busy ? Math.floor(t / 3) : 0)) ** 2)) },
    table_rows: { held: 3_300_000, room: 7_864_320, bytes: 297_000_000, ssd_share: busy ? 0.12 : null },
    conversation: { parked: 14, bytes: 9.4 * GIB, disk_bytes: 41 * GIB, disk_budget: 100 * GIB, disk_files: 57 }, kv_pool: { used_cells: 50400, total_cells: 524288 },
    hardware: { cpu: training ? 31 : 12, ram_used: 131 * GIB, ram_total: 220 * GIB, ram_parts: { experts: 60 * GIB }, gpus: [0, 1].map((i) => ({ index: i, util: load[i], mem_used: 21.4 * GIB, mem_total: 24 * GIB, power: load[i] * 3 + 30, power_limit: 320, temp: 40 + load[i] / 3, vram_parts: asleep ? {} : { experts: 14 * GIB, kv: 3 * GIB } })) },
    hardware_static: { cpu_name: "CPU of the fixture", threads: 56, gpus: [{ name: "Card of the fixture" }, { name: "Card of the fixture" }] },
    history: { tok_s: line(rate, rate / 9), slot_tok_s: [line(rate, rate / 9), [], [], []], prefill_tok_s_mean: line(play === "chat" ? 2300 : 0, play === "chat" ? 200 : 0), gpus: load.map((v) => ({ util: line(v, v / 12) })) },
  }
  return { overview, detail, frame }
}

/** Heat on the development page: `warm` is close to it, the others name what is throttled. */
export function heated(kind: string) {
  const on = (k: string) => kind === k || kind === "all", held = 0.11
  return {
    throttle: [on("card") ? "thermal" : kind === "cap" ? "power cap" : "", ""],
    thermals: {
      ram: [55, 54, 46, 48, 76, on("ram") ? 78 : kind === "cool" ? 61 : 75, 62, 65].map((temp, i) => ({ cpu: Math.floor(i / 4), channel: i % 4, temp: kind === "cool" ? Math.min(temp, 61) : temp, throttled: i === 5 && on("ram") ? held : 0 })),
      cpu: [49, on("cpu") ? 92 : 56].map((temp, cpu) => ({ cpu, temp, throttled: cpu && on("cpu") ? held : 0 })), ssd: [{ temp: on("ssd") ? 85 : 53, limit: 85 }, { temp: 47, limit: 85 }], ram_errors: 1,
    },
  }
}

/** The device guard on the development page: `start`, `hold` and `full` keep the RAM of the second processor below its limit, with more and more force; `ready` has nothing to do. */
export const guarded = (kind: string) => [["gpu", 0, 68, 87, 83], ["gpu", 1, 57, 87, 83], ["cpu", 0, 49, 92, 88], ["cpu", 1, 56, 92, 88], ["ram", 0, 55, 80, 79], ["ram", 1, kind === "ready" ? 66 : 76, 80, 76], ["ssd", 0, 53, 85, 79], ["ssd", 1, 47, 85, 79]].map(([k, index, temp, alarm, hold]) => {
  const ram = k === "ram" && index === 1
  return { id: `${k}${index}`, kind: k, index, temp, alarm, learnt: ram ? 77 : null, throttled: 0, mode: "auto", auto: hold, hold, rest: ram ? { start: 5, hold: 20, full: 60 }[kind] ?? 0 : 0 }
}) as GuardDevice[]

/** What the 2-bit copies do on the development page: used while a slot writes, there but never used, on their way to another size, or not there at all. */
export type Copies = "busy" | "still" | "unused" | "grow" | "shrink" | "empty" | "off"
export const COPY = { bytes: 1_363_149, experts: 24_576, places: (gib: number) => Math.floor((gib * GIB) / 1_363_149) }
/** The store as the engine reports it, moved on by every reading. `resize` is what a new value of the setting does. */
export function copyStore(kind: Copies) {
  let target = COPY.places(kind === "grow" ? 24 : kind === "shrink" ? 6 : kind === "empty" ? 0 : 24), room = kind === "grow" ? COPY.places(8) : kind === "shrink" ? COPY.places(24) : target, last = 0
  let held = kind === "still" || kind === "busy" ? Math.floor(room * 0.82) : room, loaded = held
  const sums = kind === "unused" || kind === "empty" ? { missed: 412_000, allowed: 0, used: 0, read_missed: 0, read_used: 0 } : { missed: 41_300_000, allowed: 23_900_000, used: 16_100_000, read_missed: 612_000, read_used: 398_000 }
  return {
    resize(gib: number) { target = COPY.places(gib) },
    at(t: number) {
      const dt = Math.max(0, t - last), way = Math.round(dt * 260), n = Math.round(dt * 5200), busy = kind === "busy" || kind === "grow" || kind === "shrink"
      last = t
      room = room < target ? Math.min(target, room + way) : Math.max(target, room - way); held = Math.min(room, held)
      const comes = Math.min(room - held, busy ? Math.round(dt * 40) : 0); held += comes; loaded += comes
      if (busy) { sums.missed += n; sums.allowed += Math.round(n * 0.58); sums.used += Math.round(n * 0.58 * (0.71 + 0.03 * Math.sin(t))); if (t % 20 < 8) { sums.read_missed += Math.round(n * 0.4); sums.read_used += Math.round(n * 0.4 * 0.64) } }
      return kind === "off" ? null : { held, room, target, experts: COPY.experts, bytes: COPY.bytes, linked: 0, loading: comes ? 32 : 0, loaded, ...sums }
    },
  }
}
