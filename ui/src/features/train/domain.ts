/** Training jobs as the pages read and write them (the server's /v1/train). No React here. */
import { every, type Counts, type Script } from "@/features/script/domain"
import type { Stage } from "@/features/script/Way"
import { duration, int, isNum, NONE } from "@/lib/format"

export type JobState = "draft" | "preparing" | "ready" | "queued" | "answering" | "running" | "pausing" | "paused" | "evaluating" | "done" | "stopped" | "failed"
export interface Progress { step?: number | null; total?: number | null; epoch?: number | null; loss?: number | null; eval_loss?: number | null; tok_s?: number | null; /** Of a knowledge pack: the most it can still take. */ eta_s?: number | null; names?: Names | null; /** Of a knowledge pack: how far its running round is, in tokens. */ round?: { done: number; all: number } | null; /** On how many cards it computes. */ cards?: number | null
  /** Of an expert list: what the trainer is at, how far its reading is, and the prompts that the model has answered before it. */ phase?: string | null; tokens?: { done: number; all: number } | null; answers?: { done: number; all: number } | null }
/** The names a knowledge pack teaches. A learnt one can open again for a while. */
/** What the trainer counts as `learnt`: said to the owner as "memorised", as no answer was looked at. */
export const MEMORISED = "Memorised: its training sentences; whether answers are right was not checked"
export interface Names { all: number; learnt: number; weak?: string[]; missed?: string[]; each?: Taught[] }
export interface Taught { name: string; learnt: boolean; passes?: number | null; loss?: number | null; texts?: number | null; weak?: boolean }
export interface Summary {
  id: string; name: string; about: string; state: JobState; progress?: Progress | null
  /** It trains a knowledge pack: its rows come from a source, its settings from the trainer. */
  pack?: boolean
  /** `experts`: it measures which experts its texts use and makes a list of them. Not sent by an older server. */
  kind?: "lora" | "pack" | "experts"
  /** The expert mode that its list is used as. */
  list?: { id: string; v: number; count: number } | null
  /** How far its data are; not sent by an older server. */
  data?: { source: string; rows: number | null; blocks: number; tests: number }
  versions: number; adapter: string | null; mode?: "now" | "night" | null; created?: number | string | null; updated?: number | string | null; why?: string | null
}
export interface Runner { state: "idle" | "training" | "waiting"; job: string | null; why: string | null; card?: "engine" | "lent" | "returning" | null }
/** Where the second card is while a pack is trained; nothing to say while the engine has both. */
export const CARD_TEXT: Record<string, string> = { lent: "A pack is being trained on card 1. Chats run on card 0, slower.", returning: "Card 1 is on its way back to the engine. Chats run on card 0 until then." }
/** `on_request` and `resume_after_s` are for knowledge packs, on servers that send `server_settings`. */
export interface NightWindow { start: string; end: string; tz: string; enabled: boolean; idle_min: number; on_request?: string; resume_after_s?: number; prepare?: string; night_cards?: string }
export interface Overview { available: boolean; reason?: string | null; runner: Runner; window: NightWindow; jobs: Summary[]; queue: string[] }

export interface TrainConfig {
  base?: string; rank: number; alpha: number; dropout: number; targets: string[]; lr: number; warmup: number; schedule: string
  batch_tokens: number; grad_accum: number; max_len: number; max_steps: number; epochs: number; weight_decay: number; clip: number; seed: number
  eval_every: number; save_every: number; early_stop: { metric: string; patience: number; min_delta: number }; init_from: string | null
}
/** One setting as the server describes it (serve/train/settings.py): the page draws its field from this. */
export interface Setting {
  key: string; group: "targets" | "common" | "advanced" | "other"; type: string; label: string; help: string; min?: number; max?: number; default: unknown
  choices?: { value: string; label: string; help?: string }[]
}
export interface Defaults { config: TrainConfig; settings: Setting[]; /** Of a job that makes an expert list; none where the model has no expert modes. */ list_settings?: Setting[]; server_settings?: Omit<Setting, "group">[]; estimates?: { tok_s?: number | null } }
/** What a run with a job's settings comes to. */
export interface Plan { parts: string[]; steps: number | null; tokens: number | null; seconds: number | null; tok_s: number | null; measured?: boolean; warnings: { key: string; message: string }[] }

/** Which column holds what: a column of chat messages, or a prompt column and an answer column. */
export interface Mapping { messages?: string; user?: string; /** What the prompt is about: it stands behind it. */ input?: string; assistant?: string; system?: string }
export type Source = "hf" | "upload" | "none"
/** What a dataset's card says about how its rows were made (serve/train/origin.py). */
export interface Origin { kind: "human" | "model" | "mixed" | "unknown"; models?: string[]; quote?: string | null; claude?: "made" | "named" | null; /** The models that the owner's script asked for the rows; `card`: the kind without them. */ script?: string[]; card?: Origin["kind"] }
export interface Filters { min_chars?: number; max_chars?: number; language?: string; where?: Record<string, unknown> }
/** One dataset of a set; `read`, `kept`, `dropped`, `train` and `eval` are there once it is prepared. */
export interface SetSource {
  repo: string; revision?: string | null; config?: string | null; split?: string | null; mapping?: Mapping | null; limit?: number; filters?: Filters | null
  licence?: string | null; origin?: Origin | null; available?: number | null; bytes?: number; files?: [number, number]
  read?: number; kept?: number; dropped?: Record<string, number>; train?: number; eval?: number
}
/** Where a version's rows came from, in its report. */
export interface Provenance { repo?: string; revision?: string | null; licence?: string | null; origin?: Origin | null; file?: string | null; written_by?: string; rows?: number | null }
export interface Inspection {
  revision?: string | null; configs?: string[]; splits?: string[]; columns?: string[]; rows?: number | null
  preview?: Record<string, unknown>[]; mapping_guess?: Mapping | null; licence?: string | null; origin?: Origin | null
}
export interface Issue { level?: string; message: string; count?: number }
export interface DataInfo {
  /** Of an expert list: rows whose answers are this model's own, prompts it has answered here, and those that it still has to. */
  answers?: { own: number; done: number; left: number } | null
  /** Of a knowledge pack: the source it is made from. */
  of?: string | null
  source?: Source | "mix"; sources?: SetSource[]; written_by?: string; synthetic?: number | null; licence?: string | null; origin?: Origin | null; repo?: string | null; config?: string | null; split?: string | null; revision?: string | null; file?: string | null
  script?: Script | null; prepared?: (Counts & { sha: string }) | null
  columns?: string[]; mapping?: Mapping | null; mapping_guess?: Mapping | null; limit?: number | null; eval_share?: number | null
  /** Of an upload: the rows of the file. */ raw_rows?: number | null
  rows?: number | null; train?: number | null; eval?: number | null; tokens?: number | null; train_tokens?: number | null
  histogram?: [number, number][] | null; issues?: (Issue | string)[] | null; preview?: Record<string, unknown>[] | null
}
export interface Judge { win: number; tie: number; loss: number; ci?: [number, number] | null }
export interface Sample { prompt: string; base: string; adapter: string; verdict?: string | null }
export interface Report {
  eval_loss?: number | { base?: number; adapter?: number } | null
  judge?: Judge | null
  regression?: { name: string; base: unknown; adapter: unknown }[]
  /** Of an expert list: how many answers have a fault that needs no judge. */
  faults?: { name: string; base: number; adapter: number; total: number }[]
  samples?: Sample[]
  recommendation?: string | null
  data?: Provenance[]
  notes?: string | string[] | null
}
/** What the trainer measured for an expert list, by the size of the list and the kind of text (versions/vN/report.json). */
export interface Found {
  counts: Record<string, Record<string, { kl: number; top1: number; tokens?: number }>>; limits: { kl: number; top1: number }; fits: Record<string, boolean>; proposed: number | null
  why?: string | null; halves?: Record<string, number>; n_expert?: number
}
export interface Version { /** Of an expert list. */ found?: Found | null; v: number; created?: number | string | null; step?: number | null; eval_loss?: number | null; adapter_state?: string | null; report?: Report | null; trained?: { config: Partial<TrainConfig>; parts: string[] } | null }
export interface State extends Progress { phase?: string; total_steps?: number | null; best?: { step: number; eval_loss: number } | null; vram_mib?: number[] | null; ram_mib?: number | null; reason?: string | null }
/** GET /v1/train/jobs/ID: the summary with its details. `state` stays the job's state; the trainer's own file is `trainer`. */
export interface JobDetail extends Omit<Summary, "versions" | "data"> {
  config: TrainConfig
  plan?: Plan | null
  data?: DataInfo | null
  prompts?: (string | { prompt: string })[] | null
  metrics?: { train?: number[][]; eval?: number[][] } | null
  trainer?: State | null
  versions: Version[]
  log_tail?: string | string[] | null
}

/** The trainer's `each` stands beside its `names`, and comes a whole round before them: here the names have it, counted by it until then. */
function withNames(t: (State & { each?: Taught[] }) | null): State | null {
  if (!t?.each?.length || t.names?.each) return t
  return { ...t, names: { ...(t.names ?? { all: t.each.length, learnt: t.each.filter((n) => n.learnt).length }), each: t.each } }
}
/** The trainer computes: its speed is known from the first batch on, the step only once it is made, which takes a large pack ten minutes. */
export const computes = (p: Progress | null | undefined): boolean => !!p?.step || (p?.tok_s ?? 0) > 0

/** The rounds of a pack in words, with how far the running one is. */
export function roundText(p: Progress | null | undefined, total = p?.total): string {
  const done = p?.step ?? 0, r = p?.round
  if (!r?.all) return `Round ${int(done)} of at most ${int(total)}`
  return `Round ${int(done + 1)} of at most ${int(total)}, ${Math.floor((100 * Math.min(r.done, r.all)) / r.all)} % of it done`
}
/** Rounds or steps made, with the part of the running one: for a bar. */
export const stepsMade = (p: Progress | null | undefined): number => (p?.step ?? 0) + (p?.round?.all ? Math.min(1, p.round.done / p.round.all) : 0)
export const speedText = (p: Progress | null | undefined): string => ((p?.tok_s ?? 0) > 0 ? `${int(p!.tok_s)} tok/s` : NONE)
export const cardsText = (p: Progress | null | undefined): string => (p?.cards ? (p.cards === 1 ? "on one card" : "on both cards") : "")

/** The answer's `state` is the job's state word, or the trainer's state file under the same name; both are read. */
export function jobDetail(raw: unknown): JobDetail {
  const r = (raw ?? {}) as Record<string, unknown>
  const file = r.state && typeof r.state === "object" ? (r.state as State) : null
  const state = (file ? r.job_state ?? (file.phase === "training" || file.phase === "loading" ? "running" : file.phase) : r.state) as JobState
  return { ...(r as unknown as JobDetail), state, trainer: withNames(file ?? (r.trainer as State | null) ?? null), versions: Array.isArray(r.versions) ? (r.versions as Version[]) : [] }
}

/* ---- states ---- */

export type Tone = "neutral" | "ember" | "read" | "ok" | "warn" | "err"
const STATES: Record<JobState, [word: string, tone: Tone, live?: boolean]> = {
  draft: ["Draft", "neutral"],
  preparing: ["Preparing data", "read", true],
  ready: ["Ready to start", "neutral"],
  queued: ["Queued", "neutral"],
  answering: ["Writing answers", "ok", true],
  running: ["Training", "ok", true],
  pausing: ["Pausing", "warn", true],
  paused: ["Paused", "warn"],
  evaluating: ["Testing the result", "ok", true],
  done: ["Done", "ok"],
  stopped: ["Stopped", "neutral"],
  failed: ["Failed", "err"],
}
/** "Start now" and "Resume" queue the job too: it starts once the engine is quiet, not at night. */
const startingSoon = (state: string, mode?: string | null): boolean => state === "queued" && mode === "now"
export function stateWord(state: string, mode?: string | null, kind?: Summary["kind"]): { word: string; tone: Tone; live: boolean } {
  if (startingSoon(state, mode)) return { word: "Starting soon", tone: "read", live: true }
  const [word, tone, live] = STATES[state as JobState] ?? [state, "neutral"]
  return { word: kind === "experts" && state === "running" ? "Measuring" : word, tone, live: !!live }
}

/** The job holds the runner, or is about to: its numbers move. */
export const isActive = (state: string): boolean => state === "preparing" || state === "answering" || state === "running" || state === "pausing" || state === "evaluating"
/** Not started yet: its page is the setup. */
export const isSetup = (job: { state: string; versions: number | unknown[]; pack?: boolean }): boolean =>
  !job.pack && (job.state === "draft" || job.state === "preparing" || job.state === "ready") && !(Array.isArray(job.versions) ? job.versions.length : job.versions)

/** Its settings can be changed for its next run: it is not running, waiting or paused. */
export const canSetUp = (state: string): boolean => ["draft", "preparing", "ready", "done", "stopped", "failed"].includes(state)

export type Verb = "start" | "pause" | "resume" | "stop" | "queue" | "unqueue" | "duplicate" | "delete"
export const VERB_WORDS: Record<Verb, string> = {
  start: "Start now", pause: "Pause", resume: "Resume", stop: "Stop", queue: "Queue for tonight", unqueue: "Remove from queue", duplicate: "Duplicate", delete: "Delete job",
}
/** What can be done at once with a job in its state, the main action first. A new run starts from its setup instead. */
export function verbsOf(state: string, mode?: string | null): Verb[] {
  if (startingSoon(state, mode)) return ["unqueue", "duplicate"]
  switch (state) {
    case "draft": case "preparing": return ["delete"]
    case "queued": return ["start", "unqueue", "duplicate"]
    case "answering": case "running": case "evaluating": return ["pause", "stop"]
    case "pausing": return ["stop"]
    case "paused": return ["resume", "stop"]
    case "ready": case "done": case "stopped": case "failed": return ["duplicate", "delete"]
    default: return []
  }
}

/* ---- the night's hours ---- */

/** Minutes that a time zone is ahead of UTC now; the viewer's own without a name, or with one that this browser does not know. */
function ahead(tz?: string): number {
  const now = Math.floor(Date.now() / 60_000) * 60_000, own = -new Date(now).getTimezoneOffset()
  if (!tz) return own
  try {
    const at = Object.fromEntries(new Intl.DateTimeFormat("en-US", { timeZone: tz, hourCycle: "h23", year: "numeric", month: "numeric", day: "numeric", hour: "numeric", minute: "numeric" }).formatToParts(now).map((x) => [x.type, Number(x.value)]))
    return (Date.UTC(at.year, at.month - 1, at.day, at.hour, at.minute) - now) / 60_000
  } catch { return own }
}
const shifted = (time: string, by: number) => { const [h, m] = time.split(":").map(Number), t = (((h * 60 + m + by) % 1440) + 1440) % 1440; return `${String(Math.floor(t / 60)).padStart(2, "0")}:${String(t % 60).padStart(2, "0")}` }
/** An hour of the server's, such as 23:00, on the viewer's clock; and one of theirs on the server's. */
export const toOwn = (time: string, tz: string, own?: string) => shifted(time, ahead(own) - ahead(tz))
export const fromOwn = (time: string, tz: string, own?: string) => shifted(time, ahead(tz) - ahead(own))

/* ---- numbers ---- */

export const when = (v: number | string | null | undefined): number | null => {
  if (isNum(v)) return v
  const t = typeof v === "string" ? Date.parse(v) : NaN
  return Number.isFinite(t) ? t / 1000 : null
}
/** A loss: three decimals are what tells two steps apart. */
export const loss = (v: unknown): string => (isNum(v) ? v.toFixed(3) : NONE)
/** A pack's job ends as soon as all is learnt, so what the trainer gives for it is the longest it can take. */
export const leftText = (job: Pick<Summary, "pack">, seconds: unknown): string => `${job.pack ? "at most " : ""}${timeLeft(seconds)}`
export const timeLeft = (seconds: unknown): string => (isNum(seconds) && seconds >= 0 ? duration(seconds < 60 ? seconds : Math.round(seconds / 60) * 60) : NONE)

export interface Curve { steps: number[]; train: (number | null)[]; eval: (number | null)[] }
/** Both curves on one row of steps, at most `points` of the training ones (the newest is always kept). */
export function curve(metrics: JobDetail["metrics"], points = 400): Curve {
  const train = metrics?.train ?? [], evals = metrics?.eval ?? []
  const every = Math.max(1, Math.ceil(train.length / points))
  const at = new Map<number, [number | null, number | null]>()
  train.forEach((row, i) => { if ((train.length - 1 - i) % every === 0) at.set(row[0], [row[1] ?? null, null]) })
  for (const [step, value] of evals) at.set(step, [at.get(step)?.[0] ?? null, value ?? null])
  const steps = [...at.keys()].sort((a, b) => a - b)
  return { steps, train: steps.map((s) => at.get(s)![0]), eval: steps.map((s) => at.get(s)![1]) }
}

/* ---- where the rows come from ---- */

/** The card's word on who made the rows, in one phrase. */
export function originText(o: Origin | null | undefined): string {
  if (!o) return "origin not recorded"
  if (o.script) return `${originText({ ...o, kind: o.card ?? "unknown", script: undefined })}; your code blocks put answers of ${o.script.join(" and ")} into ${o.kind === "model" ? "its rows" : "some rows"}`
  if (o.kind === "unknown") return "origin unknown: its card does not say how it was made"
  const models = o.models?.length ? o.models.join(", ") : "a model"
  return o.kind === "human" ? "written by people, its card says" : o.kind === "model" ? `made by ${models}, its card says` : `made by people and ${models}, its card says`
}
/** Worth a look before training on it: nobody says who made it, a model did, or Claude is mentioned. */
export const originDoubt = (o: Origin | null | undefined): boolean => !o || o.kind !== "human" || !!o.claude
export function filterText(f: Filters | null | undefined): string {
  const said = [f?.language ? `in ${f.language}` : "", f?.min_chars ? `answers of at least ${int(f.min_chars)} characters` : "", f?.max_chars !== undefined ? `answers of at most ${int(f.max_chars)} characters` : "",
    ...Object.entries(f?.where ?? {}).map(([k, v]) => `${k} = ${String(v)}`)]
  return said.filter(Boolean).join(", ")
}
/** One source of a set in a line, for the approval: how many rows, from which version, licence and origin. */
export function sourceDetail(s: SetSource): string {
  const only = filterText(s.filters), part = [s.config && s.config !== "default" ? s.config : "", s.split && s.split !== "train" ? s.split : ""].filter(Boolean).join("/")
  return [
    `up to ${int(s.limit)} rows${s.available != null ? ` of ${int(s.available)}` : ""}${part ? ` (${part})` : ""}${only ? `, only ${only}` : ""}`,
    `licence ${s.licence || "not stated"}`, originText(s.origin), s.origin?.claude ? "its card mentions Claude, check that no rows are from it" : "",
    s.files && s.files[0] < s.files[1] ? `only the first ${s.files[0]} of its ${s.files[1]} files are read` : "", `revision ${String(s.revision ?? "").slice(0, 8)}`,
  ].filter(Boolean).join("; ")
}
/** The datasets of a job's data, one or several, in the same shape. */
export const sourcesOf = (d: DataInfo): SetSource[] =>
  d.source === "mix" ? d.sources ?? [] : d.source === "hf" && d.repo && d.rows ? [{ repo: d.repo, revision: d.revision, config: d.config, split: d.split, licence: d.licence, origin: d.origin, train: d.train ?? 0, eval: d.eval ?? 0 }] : []
/** ", from a/b" or ", from 3 datasets". */
export const fromText = (d: DataInfo | null | undefined): string => {
  const from = d ? sourcesOf(d) : []
  return from.length === 1 ? ` from ${from[0].repo}` : from.length ? ` from ${from.length} datasets` : ""
}

export const issueText = (i: Issue | string): string => (typeof i === "string" ? i : `${i.message}${i.count && i.count > 1 ? ` (${i.count} rows)` : ""}`)
export const promptText = (p: string | { prompt: string }): string => (typeof p === "string" ? p : p.prompt)

/** A preview row as short labelled lines: its chat turns, or its columns. */
export function rowLines(row: Record<string, unknown>): [label: string, text: string][] {
  const turns = Array.isArray(row.messages) ? (row.messages as { role?: unknown; content?: unknown }[]) : null
  const text = (v: unknown) => (typeof v === "string" ? v : JSON.stringify(v) ?? "")
  return turns ? turns.map((m) => [String(m?.role ?? "?"), text(m?.content)]) : Object.entries(row).map(([k, v]) => [k, text(v)])
}

/** The first guess of the columns, when the server gives none. */
export function guessMapping(columns: string[], guess?: Mapping | null): Mapping {
  if (guess && (guess.messages || guess.user)) return guess
  const find = (...names: string[]) => names.map((n) => columns.find((c) => c.toLowerCase() === n)).find(Boolean)
  const messages = find("messages", "conversations", "conversation")
  if (messages) return { messages }
  return { user: find("prompt", "instruction", "question", "input", "user") ?? columns[0], assistant: find("response", "output", "answer", "completion", "assistant") ?? columns[1], system: find("system") }
}
/** The columns that nothing is made of, and of these the one that looks like the text a prompt is about. */
export function unused(columns: string[], used: (string | undefined)[]): { names: string[]; about?: string } {
  const names = columns.filter((c) => !used.includes(c))
  return { names, about: names.find((c) => /^(context|passage|input|document|article|paragraph|background|source_text|reference)s?$/i.test(c)) }
}
export const mappingReady = (m: Mapping): boolean => !!(m.messages || (m.user && m.assistant && m.user !== m.assistant))

/** "a1 b2" from the server's field errors, else its message. */
export function fieldErrors(e: unknown): Record<string, string> {
  const errors = (e as { data?: { errors?: unknown } } | null)?.data?.errors
  return errors && typeof errors === "object" ? (errors as Record<string, string>) : {}
}

/* ---- settings ---- */

/** The config with `early_stop` as dotted keys, which is how the server describes and takes settings. */
export function flatConfig(cfg: TrainConfig): Record<string, unknown> {
  const { early_stop, ...rest } = cfg
  return { ...rest, "early_stop.patience": early_stop?.patience, "early_stop.min_delta": early_stop?.min_delta }
}
/** The typed text and picked parts that differ from what is saved. Text that is no number goes as it is: the server names it. */
export function changesOf(saved: Record<string, unknown>, typed: Record<string, string>, targets: string[] | null): Record<string, unknown> {
  const out: Record<string, unknown> = {}
  for (const [key, text] of Object.entries(typed)) {
    const v = text.trim() && Number.isFinite(Number(text)) ? Number(text) : text
    if (v !== saved[key]) out[key] = v
  }
  const had = Array.isArray(saved.targets) ? (saved.targets as string[]) : []
  if (targets && (targets.length !== had.length || targets.some((t) => !had.includes(t)))) out.targets = targets
  return out
}
/** "Attention layers and shared experts": what is trained, inside a sentence or at its start. */
export const partsText = (parts: string[] | undefined): string =>
  (parts ?? []).map((p, i) => (i ? p[0].toLowerCase() + p.slice(1) : p)).join(", ").replace(/, ([^,]*)$/, " and $1")
/** The settings that decide a run, in a line. */
export const settingsText = (cfg: Partial<TrainConfig>): string =>
  [cfg.rank != null && `rank ${cfg.rank}`, cfg.alpha != null && `alpha ${cfg.alpha}`, cfg.lr != null && `learning rate ${cfg.lr}`,
    cfg.epochs != null && `${cfg.epochs} ${cfg.epochs === 1 ? "pass" : "passes"}`, cfg.batch_tokens != null && `batch ${int(cfg.batch_tokens)} tokens${(cfg.grad_accum ?? 1) > 1 ? ` × ${cfg.grad_accum}` : ""}`,
    cfg.max_len != null && `examples up to ${int(cfg.max_len)} tokens`].filter(Boolean).join(", ")
/** How long the run is: "About 1h 20m of training, 290 steps at 110 tokens a second". */
export function planText(plan: Plan): string {
  if (plan.steps == null) return "No estimate yet: the data is not prepared"
  const steps = `${int(plan.steps)} ${plan.steps === 1 ? "step" : "steps"}`
  return plan.seconds == null ? `About ${steps}; no time yet, as no training speed has been measured here`
    : `About ${timeLeft(Math.max(60, plan.seconds))} of training, ${steps} at ${int(plan.tok_s)} tokens a second${plan.measured === false ? ", the usual speed here: this trainer has not run yet" : ""}`
}

/** A source row as the chat it will be trained as, for the preview before preparing. */
export function asTurns(row: Record<string, unknown>, m: Mapping): Record<string, unknown> {
  if (m.messages) return Array.isArray(row[m.messages]) ? { messages: row[m.messages] } : { [m.messages]: row[m.messages] }
  const turn = (role: string, column: string | undefined) => (column ? [{ role, content: row[column] ?? "" }] : [])
  return { messages: [...turn("system", m.system), ...(m.user ? [{ role: "user", content: [row[m.user], m.input ? row[m.input] : ""].filter((v) => typeof v !== "string" || v.trim()).map(String).join("\n\n") }] : []), ...turn("assistant", m.assistant)] }
}
export const ACCEPTED = [".jsonl", ".json", ".csv", ".parquet", ".txt"]

/** A job that never ran has nothing to count, plot or test. */
export function hasRun(job: JobDetail): boolean {
  const lines = curve(job.metrics)
  return ["answering", "running", "evaluating", "pausing"].includes(job.state) || (job.trainer?.step ?? job.progress?.step) != null || lines.steps.length > 0 || job.versions.length > 0
}

/* ---- expert lists ---- */

export const isList = (job: { kind?: Summary["kind"] }): boolean => job.kind === "experts"
/** The sizes measured, the largest first. */
export const countsOf = (f: Found | null | undefined): number[] => Object.keys(f?.counts ?? {}).map(Number).sort((a, b) => b - a)
const SET_NAMES: Record<string, string> = { own: "Your texts", vietnamese: "Multilingual chat", tools: "Tool calls", code: "Code", knowledge: "General knowledge" }
export const setName = (s: string): string => SET_NAMES[s] ?? s
/** The kinds of text on which a list of `count` is too far from the full model. */
export const outside = (f: Found, count: number): string[] => Object.entries(f.counts[count] ?? {}).filter(([, m]) => m.kl > f.limits.kl || m.top1 < f.limits.top1).map(([s]) => s)
const PHASES: Record<string, string> = { loading: "Loading the model", measuring: "Reading the texts", choosing: "Choosing the experts", checking: "Checking the lists" }
/** How far its run is, in the thing it counts at the moment. */
export function listProgress(job: Pick<Summary, "state" | "progress">): { done: number; all: number; text: string } | null {
  const p = job.progress
  if (p?.tokens?.all) return { ...p.tokens, text: `${PHASES[p.phase ?? ""] ?? "Run"}, ${Math.floor((100 * p.tokens.done) / p.tokens.all)} % of the whole run` }
  if (p?.answers?.all) return { ...p.answers, text: `${int(p.answers.done)} of up to ${int(p.answers.all)} prompts answered` }
  return null
}
/** The settings of an expert list's job in a line; the names of its sizes are the server's. */
export function listText(cfg: Record<string, unknown>, settings: Setting[] | undefined): string {
  const size = settings?.find((s) => s.key === "size")?.choices?.find((c) => c.value === cfg.size)?.label ?? String(cfg.size ?? "")
  return [size, isNum(cfg.tokens) && `up to ${int(cfg.tokens)} tokens of each kind of text`, isNum(cfg.guard_share) && `general texts count ${Math.round(cfg.guard_share * 100)} %`].filter(Boolean).join(", ")
}
/** What the model has to write before it can measure. */
export function answersText(a: DataInfo["answers"]): string {
  if (!a) return "Known once the data is prepared"
  return a.left ? `The model writes up to ${int(a.left)} answers of its own first, at night only${a.done ? `; ${int(a.done)} are there` : ""}` : a.done ? `${int(a.done)} written by the model` : "Your rows have this model's answers already"
}

/** The same way for a row of the list, from what the overview tells. */
export function shortWay(job: Summary): Pick<Stage, "id" | "name" | "tone" | "live">[] {
  const d = job.data, word = stateWord(job.state, job.mode, job.kind), tone = (on: unknown) => (on ? "ok" : "neutral") as Tone, begun = !["draft", "preparing", "ready"].includes(job.state)
  if (isList(job)) {
    return [{ id: "data", name: "Data", tone: tone(d && d.source !== "none" || d?.rows) }, { id: "blocks", name: "Blocks", tone: tone(d?.blocks) }, { id: "split", name: "Check and split", tone: tone(d?.rows), live: job.state === "preparing" },
      { id: "answers", name: "Answers", tone: tone(job.versions || job.progress?.tokens), live: job.state === "answering" }, { id: "train", name: "Measuring", tone: begun && job.state !== "answering" ? word.tone : tone(job.versions), live: job.state === "running" }, { id: "use", name: "In use", tone: tone(job.list) }]
  }
  return [{ id: "data", name: "Data", tone: tone(d && d.source !== "none" || d?.rows) }, { id: "blocks", name: "Blocks", tone: tone(d?.blocks) }, { id: "split", name: "Check and split", tone: tone(d?.rows), live: job.state === "preparing" }, { id: "test", name: "Test set", tone: tone(d?.tests) },
    { id: "train", name: "Training", tone: begun ? word.tone : tone(job.versions), live: job.state === "running" }, { id: "report", name: "Test", tone: tone(job.versions), live: job.state === "evaluating" }, { id: "use", name: "In use", tone: tone(job.adapter) }]
}

/** The way of a job's rows on one strip. `step`: opens a step of the setup. */
export function wayOf(job: JobDetail, step?: (to: "data" | "test") => void): Stage[] {
  const d = job.data, some = every(d?.script).filter((b) => !b.off).length, made = d?.prepared, word = stateWord(job.state, job.mode, job.kind), n = (job.prompts ?? []).length
  const list = isList(job), a = d?.answers
  const p = job.trainer ?? job.progress, best = job.versions.at(-1), judge = best?.report?.judge, total = p?.total ?? (p as State | null)?.total_steps
  const sources = d?.sources?.length, rows = d?.rows ?? undefined, data = step && (() => step("data"))
  const begin: Stage[] = [
    { id: "data", name: "Data", go: data, tone: rows !== undefined ? "ok" : "neutral", out: made?.in, note: sources ? `${sources} datasets` : d?.repo ?? d?.file ?? (d?.source === "none" ? "written by the model" : "not chosen yet") },
    { id: "blocks", name: "Blocks", go: data, tone: !some ? "neutral" : made?.failed ? "warn" : "ok", out: made?.out, note: some ? `${int(some)} ${some === 1 ? "block" : "blocks"}${made ? `, ${int(made.out)} out` : ""}` : "none, rows go through as they are" },
    { id: "split", name: "Check and split", go: data, live: job.state === "preparing", tone: rows !== undefined ? "ok" : "neutral", out: rows, note: rows !== undefined ? `${int(d?.train ?? 0)} ${list ? "to measure" : "to learn from"}, ${int(d?.eval ?? 0)} to check` : "not prepared yet" },
  ]
  if (list) {
    const f = best?.found
    return [...begin,
      { id: "answers", name: "Answers", go: job.state === "answering" ? "run" : undefined, live: job.state === "answering", tone: a && !a.left ? "ok" : "neutral", note: !a ? "after the data" : a.left ? `up to ${int(a.left)} to write, at night` : a.done ? `${int(a.done)} written by the model` : "the model's own already" },
      { id: "train", name: "Measuring", go: hasRun(job) ? "run" : undefined, tone: job.state === "answering" ? "neutral" : word.tone, live: job.state === "running", note: job.state === "answering" ? "after the answers" : listProgress(job) && job.state === "running" ? PHASES[p?.phase ?? ""]?.toLowerCase() ?? "at work" : word.word.toLowerCase() },
      { id: "report", name: "Check", go: best ? "versions" : undefined, tone: !best ? "neutral" : f?.proposed ? "ok" : "warn", note: !best ? "after the measuring" : f?.proposed ? `${f.proposed} experts proposed` : "no size is close enough" },
      { id: "use", name: "In use", go: job.list ? "versions" : undefined, tone: job.list ? "ok" : "neutral", note: job.list ? `as ${job.list.id}` : "not yet" },
    ]
  }
  return [...begin,
    { id: "test", name: "Test set", go: step && (() => step("test")), tone: n ? "ok" : "neutral", note: n ? `${int(n)} ${n === 1 ? "prompt" : "prompts"}` : "none of its own" },
    { id: "train", name: "Training", go: hasRun(job) ? "run" : undefined, tone: word.tone, live: word.live, note: job.state === "running" && total ? `step ${int(p?.step ?? 0)} of ${int(total)}` : word.word.toLowerCase() },
    { id: "report", name: "Test", go: best ? "versions" : undefined, tone: best?.report ? "ok" : "neutral", note: judge ? `better in ${int(judge.win)}, worse in ${int(judge.loss)}` : best ? "no report" : "after the training" },
    { id: "use", name: "In use", go: job.adapter ? "versions" : undefined, tone: job.adapter ? "ok" : "neutral", note: job.adapter ? `in the library as ${job.adapter}` : "not in the library yet" },
  ]
}
