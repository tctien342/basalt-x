// Hugging Face, read straight from the browser (CORS and Range work there): LoRA search and what one holds.
// Nothing about the user or the engine is sent. Everything read is written by strangers: data, never run.
import type { Obj } from "./tools"

const HUB = "https://huggingface.co"
const HEADER_MAX = 8 << 20, CARD_MAX = 6000, CARD_READ = 64 << 10, STATE_MAX = 2 << 20, NAMES_MAX = 20, FETCH_MAX = 2 ** 31, MAX_RANK = 256

/* What the engine runs. Mirrors serve/engine/lora.py (KIND, EXPERT_KIND, MAX_RANK, DTYPES, TARGET) and
   serve/engine/lora_experts.py (PARAMS, NAME); FORBIDDEN is serve/engine/lora_audit.py FORBIDDEN_CONFIG. */
const BLOCKS: Record<string, string> = {
  q_proj: "self_attn", k_proj: "self_attn", v_proj: "self_attn", o_proj: "self_attn",
  in_proj_qkv: "linear_attn", in_proj_z: "linear_attn", in_proj_a: "linear_attn", in_proj_b: "linear_attn", out_proj: "linear_attn",
  "shared_expert.gate_proj": "mlp", "shared_expert.up_proj": "mlp", "shared_expert.down_proj": "mlp",
}
const KINDS = ["lm_head", ...Object.keys(BLOCKS)]
const EXPERT_PARAMS = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"]
const FORBIDDEN = ["use_dora", "fan_in_fan_out", "modules_to_save", "layers_to_transform", "trainable_token_indices",
  "alora_invocation_tokens", "layer_replication", "target_parameters", "loftq_config", "use_qalora", "megatron_config"]
const DTYPES = ["F32", "F16", "BF16"]
const PREFIX = String.raw`base_model\.model\.(?:model\.)?(?:language_model\.)?`
const TARGET = new RegExp(`^${PREFIX}(?:layers\\.\\d+\\.(self_attn|linear_attn|mlp)\\.([a-z_]+(?:\\.[a-z_]+)?)|(lm_head))\\.lora_[AB]\\.weight$`)
const EXPERTS = new RegExp(`^${PREFIX}layers\\.\\d+\\.mlp\\.experts\\.(?:base_layer\\.)*lora_[AB]\\.weight$`)

export interface Verdict { runs: "yes" | "check" | "no"; reason: string }
export type Tensors = Record<string, { dtype?: unknown }>

const isObj = (v: unknown): v is Obj => !!v && typeof v === "object" && !Array.isArray(v)
/** Python's truth: what the engine's audit calls "set". */
const set = (v: unknown) => !!v && (typeof v !== "object" || Object.keys(v).length > 0)
const some = (names: string[]) => `${names.slice(0, 5).join(", ")}${names.length > 5 ? ` and ${names.length - 5} more` : ""}`
/** A tensor's module, layers folded: "linear_attn.in_proj_a". */
const moduleName = (tensor: string) => tensor.replace(new RegExp(`^${PREFIX}`), "").replace(/layers\.\d+\./, "").replace(/\.(?:base_layer\.)*lora_\w+(\.weight)?$/, "")

export function modulesOf(tensors: Tensors): string[] {
  const count = new Map<string, number>()
  for (const [name, t] of Object.entries(tensors)) if (name !== "__metadata__" && isObj(t) && !/lora_B\.weight$/.test(name)) count.set(moduleName(name), (count.get(moduleName(name)) ?? 0) + 1)
  return [...count].map(([name, n]) => `${name}×${n}`)
}

/** The modules a config names, layers folded: some list every layer's. */
const foldedTargets = (names: unknown[]) => [...new Set(names.map((n) => clip(String(n).replace(/^.*layers\.\d+\./, ""), 80)))].slice(0, 40)

/** `tensors` is the safetensors header, or null with why it was not read. */
export function verdict(config: Obj, tensors: Tensors | null, unread = "the tensor list was not read"): Verdict {
  const no: string[] = [], unknown = new Set<string>()
  const params = Array.isArray(config.target_parameters) ? config.target_parameters : []
  const experts = params.length > 0 && params.every((p) => EXPERT_PARAMS.includes(String(p)))
  if (set(config.peft_type) && config.peft_type !== "LORA") no.push(`${String(config.peft_type)} is not LoRA`)
  for (const key of FORBIDDEN) if (set(config[key]) && !(key === "target_parameters" && experts)) no.push(`config sets ${key}`)
  if (config.bias !== undefined && config.bias !== "none") no.push("it trains biases")
  if (typeof config.r === "number" && config.r > MAX_RANK) no.push(`rank ${config.r} is above ${MAX_RANK}`)
  let routed = experts
  if (tensors) {
    for (const [name, t] of Object.entries(tensors)) {
      if (name === "__metadata__") continue
      const m = TARGET.exec(name)
      if (experts && EXPERTS.test(name)) routed = true
      else if (!m || !(m[3] || (Object.hasOwn(BLOCKS, m[2]) && BLOCKS[m[2]] === m[1]))) unknown.add(moduleName(name))
      if (isObj(t) && !DTYPES.includes(String(t.dtype))) no.push(`${String(t.dtype)} weights`)
    }
  } else if (Array.isArray(config.target_modules)) {
    // PEFT matches a name by its end: "up_proj" means every module ending in it
    for (const t of config.target_modules.map(String)) if (!KINDS.some((k) => t === k || t.endsWith(`.${k}`) || k.endsWith(`.${t}`))) unknown.add(t)
  }
  if (unknown.size) no.push(`the engine does not have ${some([...unknown])}`)
  if (no.length) return { runs: "no", reason: [...new Set(no)].slice(0, 3).join("; ") }
  if (routed) return { runs: "check", reason: "changes the routed experts: large, and an alias takes only one such adapter" }
  if (!tensors) return { runs: "check", reason: unread }
  return { runs: "yes", reason: "the engine runs every module it changes" }
}

/* ---- the base model ---- */

const clip = (v: unknown, n = 120) => { const s = String(v); return s.length > n ? `${s.slice(0, n)}…` : s }
/** The texts in `v`, a list or a single one. */
const texts = (v: unknown): string[] => (Array.isArray(v) ? v : [v]).filter((x): x is string => typeof x === "string" && !!x.trim()).map((x) => x.trim())
/** What a repository declares of itself: its card's front matter, as Hugging Face read it, and the tags made from it. */
const declared = (info: Obj, key: "base_model" | "datasets", tag: RegExp): string[] =>
  [...new Set([...texts(isObj(info.cardData) ? info.cardData[key] : undefined), ...texts(info.tags).flatMap((t) => tag.exec(t)?.[1] ?? [])])]
const basesOf = (info: Obj) => declared(info, "base_model", /^base_model:(?:[a-z_]+:)?([^:]+)$/)
const datasetsOf = (info: Obj) => declared(info, "datasets", /^dataset:(.+)$/)

const plain = (name: string) => name.toLowerCase().replace(/[^a-z0-9]+/g, "")
type Relation = "ours" | "copy" | "other" | "unclear"

/** How a stated base relates to ours. "other" needs a ground: the same publisher's other model, or another architecture. */
async function relation(name: string, ours: string, signal?: AbortSignal): Promise<Relation> {
  if (name.toLowerCase() === ours.toLowerCase()) return "ours"
  if (plain(name).includes(plain(ours.split("/")[1]))) return "copy"
  if (!isRepo(name)) return "unclear"
  if (name.split("/")[0].toLowerCase() === ours.split("/")[0].toLowerCase()) return "other"
  const kind = (info: Obj) => (isObj(info.config) && typeof info.config.model_type === "string" ? info.config.model_type : "")
  try {
    const [its, own] = await Promise.all([repoInfo(name, undefined, signal), repoInfo(ours, undefined, signal)])
    if (basesOf(its).some((b) => plain(b).includes(plain(ours.split("/")[1])))) return "copy"
    return kind(its) && kind(own) && kind(its) !== kind(own) ? "other" : "unclear"
  } catch (e) {
    if ((e as Error).name === "AbortError") throw e
    return "unclear"
  }
}

/** Whether an adapter was made for our base: `trained` is what its config names, `card` what its repository declares. */
export async function baseVerdict(trained: unknown, card: string[], ours: string, signal?: AbortSignal): Promise<Verdict> {
  if (!isRepo(ours)) return { runs: "check", reason: "the library names no base model to compare with" }
  const own = texts(trained)[0], named = [...new Set([...(own ? [own] : []), ...card.slice(0, 5)])]
  if (!named.length) return { runs: "check", reason: "it does not say which model it was made for" }
  const of = new Map(await Promise.all(named.map(async (n) => [n, await relation(n, ours, signal)] as const)))
  const all = (r: Relation) => named.filter((n) => of.get(n) === r), say = (names: string[]) => some(names.map((n) => clip(n)))
  if (all("ours").length) return own && of.get(own) === "other" ? { runs: "check", reason: `its config names ${clip(own)}, its card ${ours}` } : { runs: "yes", reason: "" }
  if (all("copy").length) return { runs: "check", reason: `made for ${say(all("copy"))}, a copy or a fine-tune of ${ours}` }
  // a folder on someone's disk says nothing: the repository names decide
  const repos = named.filter(isRepo)
  if (repos.length && repos.every((n) => of.get(n) === "other")) return { runs: "no", reason: `made for ${say(repos)}, another model than ${ours}` }
  return { runs: "check", reason: `made for ${say(named)}: not known to be ${ours}` }
}
function withBase(v: Verdict, base: Verdict): Verdict {
  if (base.runs === "yes" || (v.runs === "no" && base.runs === "check")) return v
  return { runs: base.runs, reason: v.runs === "yes" ? base.reason : `${base.reason}; ${v.reason}` }
}

/* ---- http ---- */

async function get(url: string, signal?: AbortSignal, range?: string): Promise<Response> {
  let r: Response
  try {
    r = await fetch(url, { signal, credentials: "omit", referrerPolicy: "no-referrer", ...(range ? { headers: { Range: `bytes=${range}` } } : {}) })
  } catch (e) {
    if ((e as Error).name === "AbortError") throw e
    throw new Error(`Hugging Face could not be reached: ${(e as Error).message}`)
  }
  if (range && r.status === 200) { void r.body?.cancel(); throw new Error("Hugging Face sent the whole file instead of the part asked for") }
  if (!r.ok) throw new Error(`Hugging Face answered ${r.status}${r.status === 401 || r.status === 404 ? " (no such repository, revision or file, or it is private)" : ""}`)
  return r
}
const fileUrl = (repo: string, sha: string, path: string) => `${HUB}/${repo}/resolve/${sha}/${path.split("/").map(encodeURIComponent).join("/")}`
const join = (dir: string, name: string) => (dir ? `${dir}/${name}` : name)

export const isRepo = (v: unknown): v is string => typeof v === "string" && /^[A-Za-z0-9_-][\w.-]*\/[A-Za-z0-9_-][\w.-]*$/.test(v)

/** "owner/name", or a link to a model on huggingface.co: the page, or a folder or file of a revision. Null for anything else. */
export function repoOf(value: unknown): { repo: string; revision?: string; folder?: string } | null {
  if (isRepo(value)) return { repo: value }
  if (typeof value !== "string") return null
  try {
    const at = new URL(value.trim())
    if (at.origin !== HUB || at.username || at.password) return null
    const [owner, name, view, revision, ...path] = at.pathname.split("/").filter(Boolean).map(decodeURIComponent), repo = `${owner}/${name}`
    if (!name || !isRepo(repo) || ["datasets", "spaces"].includes(owner)) return null
    if (!["tree", "blob", "resolve"].includes(view) || !revision) return { repo }
    const folder = (view === "tree" ? path : path.slice(0, -1)).join("/")
    return { repo, ...(revision === "main" ? {} : { revision }), ...(folder ? { folder } : {}) }
  } catch {
    return null
  }
}

interface File { rfilename: string; size?: number }
const filesOf = (info: Obj): File[] => (Array.isArray(info.siblings) ? info.siblings.filter((s): s is File & Obj => isObj(s) && typeof s.rfilename === "string") : [])

/** The folders that hold a PEFT adapter the engine can read, the top one first. */
function adapterDirs(files: File[]): string[] {
  const names = new Set(files.map((f) => f.rfilename))
  return files.map((f) => f.rfilename).filter((n) => /(^|\/)adapter_config\.json$/.test(n)).map((n) => n.slice(0, -"adapter_config.json".length).replace(/\/$/, ""))
    .filter((d) => names.has(join(d, "adapter_model.safetensors"))).sort((a, b) => a.length - b.length || a.localeCompare(b))
}

async function readHeader(url: string, signal?: AbortSignal): Promise<Tensors> {
  const first = await (await get(url, signal, "0-7")).arrayBuffer()
  const length = first.byteLength === 8 ? Number(new DataView(first).getBigUint64(0, true)) : 0
  if (length < 2) throw new Error("adapter_model.safetensors is not a safetensors file")
  if (length > HEADER_MAX) throw new Error("its tensor list is above 8 MB and was not read")
  const header: unknown = await (await get(url, signal, `8-${7 + length}`)).json()
  if (!isObj(header)) throw new Error("adapter_model.safetensors has no tensor list")
  return header as Tensors
}

async function judge(repo: string, sha: string, dir: string, signal?: AbortSignal) {
  const config: unknown = await (await get(fileUrl(repo, sha, join(dir, "adapter_config.json")), signal)).json()
  if (!isObj(config)) throw new Error("adapter_config.json is not an object")
  let tensors: Tensors | null = null, unread = ""
  try {
    tensors = await readHeader(fileUrl(repo, sha, join(dir, "adapter_model.safetensors")), signal)
  } catch (e) {
    if ((e as Error).name === "AbortError") throw e
    unread = (e as Error).message
  }
  return { config, tensors, ...verdict(config, tensors, unread) }
}

/* ---- the card ---- */

/** The model card as text, at most `max` characters: what says how to use it and how it was trained first, in the card's order. */
export function cardText(markdown: string, max = CARD_MAX): string {
  const text = markdown.slice(0, CARD_READ).replace(/^---\r?\n[\s\S]*?\r?\n---\r?\n/, "").replace(/<!--[\s\S]*?-->|<[^>\n]*>|!\[[^\]]*\]\([^)]*\)/g, "").replace(/\r/g, "").trim()
  if (text.length <= max) return text
  const use = /strength|scale|weight|usage|how to use|trigger|prompt/i, train = /train|dataset|epoch|learning.?rate|hyper.?param|fine.?tun/i
  let heading = ""
  const blocks = text.split(/\n\s*\n/).map((block, i) => {
    if (/^#{1,6} /.test(block)) heading = block.split("\n")[0]
    return { block, i, use: use.test(heading) || use.test(block), train: train.test(heading) || train.test(block) }
  })
  const kept: typeof blocks = []
  let room = max
  const take = (which: (b: (typeof blocks)[number]) => boolean, share: number) => {
    let left = Math.min(share, room)
    for (const b of blocks) if (which(b) && !kept.includes(b) && b.block.length + 4 <= left) { kept.push(b); left -= b.block.length + 4; room -= b.block.length + 4 }
  }
  take((b) => b.train, max / 2)          // neither part may crowd out the other
  take((b) => b.use, max)
  take((b) => b.train, max)
  take(() => true, max)
  if (!kept.length) return text.slice(0, max)
  return kept.sort((a, b) => a.i - b.i).map((b, n, all) => (n && b.i !== all[n - 1].i + 1 ? `…\n\n${b.block}` : b.block)).join("\n\n").slice(0, max)
}

/* ---- the calls ---- */

export interface Found extends Verdict { repo: string; downloads: number; likes: number; license: string; updated: string; revision: string }

const licenseOf = (info: Obj) => (Array.isArray(info.tags) ? info.tags.map(String).find((t) => t.startsWith("license:"))?.slice(8) : undefined) ?? "none stated"

/** `base`: the model's repository, as the library's registry names it. */
export async function searchHub(base: string, query: string, limit: number, signal?: AbortSignal): Promise<Found[]> {
  const q = `filter=base_model:adapter:${base}&search=${encodeURIComponent(query)}&sort=downloads&direction=-1&limit=${limit}&full=true`
  const got: unknown = await (await get(`${HUB}/api/models?${q}`, signal)).json()
  const rows = (Array.isArray(got) ? got : []).filter((r): r is Obj & { id: string; sha: string } => isObj(r) && isRepo(r.id) && /^[0-9a-f]{40}$/.test(String(r.sha)))
  return Promise.all(rows.map(async (r) => {
    const files = filesOf(r), dirs = adapterDirs(files)
    let v: Verdict
    if (dirs.length > 1 && dirs[0] !== "") v = { runs: "check", reason: `${dirs.length} adapters in folders: inspect to choose one` }
    else if (dirs.length) {
      try {
        const got = await judge(r.id, r.sha, dirs[0], signal)
        v = withBase(got, await baseVerdict(got.config.base_model_name_or_path, basesOf(r), base, signal))
        v = { runs: v.runs, reason: v.reason }
      } catch (e) {
        if ((e as Error).name === "AbortError") throw e
        v = { runs: "check", reason: (e as Error).message }
      }
    } else if (files.some((f) => f.rfilename.endsWith(".gguf"))) v = { runs: "check", reason: "only GGUF files: inspect to see whether one is an adapter" }
    else v = { runs: "no", reason: "no PEFT safetensors or GGUF adapter in it" }
    return { repo: r.id, downloads: Number(r.downloads) || 0, likes: Number(r.likes) || 0, license: licenseOf(r), updated: String(r.lastModified ?? "").slice(0, 10), revision: r.sha, ...v }
  }))
}

async function repoInfo(repo: string, revision?: string, signal?: AbortSignal): Promise<Obj & { sha: string; files: File[] }> {
  const got: unknown = await (await get(`${HUB}/api/models/${repo}${revision ? `/revision/${encodeURIComponent(revision)}` : ""}?blobs=true`, signal)).json()
  if (!isObj(got) || !/^[0-9a-f]{40}$/.test(String(got.sha))) throw new Error("Hugging Face gave no commit for the repository")
  return { ...got, sha: String(got.sha), files: filesOf(got) }
}

/** What the engine would download for this choice, in bytes. */
export async function downloadSize(repo: string, revision: string, subfolder: string, file: string, signal?: AbortSignal): Promise<number> {
  const path = join(subfolder, file || "adapter_model.safetensors")
  const hit = (await repoInfo(repo, revision, signal)).files.find((f) => f.rfilename === path)
  if (!hit) throw new Error(`${repo} has no ${path} at this revision`)
  return hit.size ?? 0
}

export const mib = (bytes: number) => Math.round((bytes / 2 ** 20) * 10) / 10

/** How far a run went, from the trainer_state.json beside an adapter (or in its last checkpoint): numbers only. */
async function trainerState(repo: string, sha: string, dir: string, files: File[], signal?: AbortSignal): Promise<Obj | undefined> {
  const depth = (f: File) => f.rfilename.split("/").length, step = (f: File) => Number(/checkpoint-(\d+)\/[^/]*$/.exec(f.rfilename)?.[1] ?? 0)
  const file = files.filter((f) => /(^|\/)trainer_state\.json$/.test(f.rfilename) && f.rfilename.startsWith(dir && `${dir}/`) && (f.size ?? Infinity) <= STATE_MAX)
    .sort((a, b) => depth(a) - depth(b) || step(b) - step(a))[0]
  if (!file) return undefined
  try {
    const got: unknown = await (await get(fileUrl(repo, sha, file.rfilename), signal)).json()
    if (!isObj(got)) return undefined
    const log = (Array.isArray(got.log_history) ? got.log_history : []).filter(isObj)
    const last = (key: string) => log.findLast((x) => Number.isFinite(x[key]))?.[key]
    const facts = { epoch: got.epoch, steps: got.global_step, batch_size: got.train_batch_size, last_loss: last("loss"), last_eval_loss: last("eval_loss"),
      learning_rate: log.reduce<number | undefined>((m, x) => (Number.isFinite(x.learning_rate) ? Math.max(m ?? 0, x.learning_rate as number) : m), undefined) }
    return { file: file.rfilename, ...Object.fromEntries(Object.entries(facts).filter(([, v]) => Number.isFinite(v))) }
  } catch (e) {
    if ((e as Error).name === "AbortError") throw e
    return undefined
  }
}

/** One repository at its newest commit, or `revision`'s: the adapter in `subfolder` (or the only or top one), what it was made for and
 * from, and what else there is. `base`: our model's repository. */
export async function inspectHub(repo: string, subfolder: string | undefined, base: string, revision?: string, signal?: AbortSignal) {
  const info = await repoInfo(repo, revision, signal), { sha, files } = info
  const dirs = adapterDirs(files)
  // a GGUF above the engine's fetch limit is a whole model, not an adapter
  const ggufs = files.filter((f) => f.rfilename.endsWith(".gguf") && (f.size ?? 0) <= FETCH_MAX)
  const choices = [
    ...dirs.map((d) => ({ subfolder: d })),
    ...ggufs.map((f) => { const at = f.rfilename.lastIndexOf("/"); return { subfolder: f.rfilename.slice(0, Math.max(0, at)), file: f.rfilename.slice(at + 1), size_mib: mib(f.size ?? 0) } }),
  ]
  const wanted = subfolder?.replace(/^\/+|\/+$/g, "")
  const dir = wanted !== undefined ? (dirs.includes(wanted) ? wanted : undefined) : dirs[0] === "" || dirs.length === 1 ? dirs[0] : undefined
  const out: Obj = { repo, revision: sha, license: licenseOf(info), ...(choices.length > 1 ? { choices: choices.slice(0, 30) } : {}) }
  let trained: unknown
  if (dir !== undefined) {
    const got = await judge(repo, sha, dir, signal), c = got.config
    trained = c.base_model_name_or_path
    const size = files.find((f) => f.rfilename === join(dir, "adapter_model.safetensors"))?.size ?? 0
    Object.assign(out, {
      subfolder: dir, runs: got.runs, reason: got.reason, size_mib: mib(size), rank: c.r, alpha: c.lora_alpha, dropout: c.lora_dropout, target_modules: Array.isArray(c.target_modules) ? foldedTargets(c.target_modules) : c.target_modules && clip(c.target_modules, 300),
      modules_to_save: c.modules_to_save ?? null, use_dora: !!c.use_dora, use_rslora: !!c.use_rslora, ...(got.tensors ? { modules: modulesOf(got.tensors) } : {}),
    })
  } else {
    const inDir = choices.filter((c) => wanted === undefined || c.subfolder === wanted)
    const only = inDir.length === 1 && "file" in inDir[0] ? inDir[0] : undefined
    Object.assign(out, only ? { ...only, runs: "check", reason: "a GGUF adapter: the engine audits it when it is added" }
      : inDir.length ? { runs: "check", reason: "several adapters: choose from choices (subfolder, and file for GGUF)" }
        : { runs: "no", reason: wanted === undefined ? "no PEFT safetensors or GGUF adapter in it" : `no adapter in ${wanted || "the top folder"}` })
  }
  const bases = basesOf(info), sets = datasetsOf(info)
  if (choices.length) Object.assign(out, withBase(out as unknown as Verdict, await baseVerdict(trained, bases, base, signal)))
  Object.assign(out, {
    base_model: [...new Set([...texts(trained), ...bases])].slice(0, 5).map((n) => clip(n)), our_base_model: base,
    datasets: sets.slice(0, NAMES_MAX).map((n) => clip(n)),
    ...(sets.length ? {} : { datasets_note: "No training dataset is declared. The card may still say what it was trained on." }),
    ...(sets.length > NAMES_MAX ? { datasets_note: `${sets.length} are declared, the first ${NAMES_MAX} are listed.` } : {}),
  })
  const run = choices.length ? await trainerState(repo, sha, dir ?? wanted ?? "", files, signal) : undefined
  if (run) out.trainer_state = run
  const names = new Set(files.map((f) => f.rfilename)), readme = [join(dir ?? wanted ?? "", "README.md"), "README.md"].find((n) => names.has(n))
  if (readme) {
    const big = (files.find((f) => f.rfilename === readme)?.size ?? 0) > CARD_READ
    try { out.card = cardText(await (await get(fileUrl(repo, sha, readme), signal, big ? `0-${CARD_READ - 1}` : undefined)).text()) } catch (e) { if ((e as Error).name === "AbortError") throw e }
  }
  return out
}
