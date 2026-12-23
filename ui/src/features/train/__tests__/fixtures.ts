/** One server's worth of training answers, shaped as the contract says, for the tests and the preview. */
export const CONFIG = {
  base: "qwen3.8-flash-next", rank: 16, alpha: 32, dropout: 0, targets: ["attention", "gdn"], lr: 0.0001, warmup: 20, schedule: "cosine", batch_tokens: 1024, grad_accum: 4, max_len: 4096,
  max_steps: 2000, epochs: 3, weight_decay: 0.01, clip: 1, seed: 1, eval_every: 50, save_every: 100, early_stop: { metric: "eval_loss", patience: 5, min_delta: 0.002 }, init_from: null,
}
export const PLAN = { parts: ["Attention layers", "Recurrent (GDN) layers"], steps: 290, tokens: 1_038_000, seconds: 7600, tok_s: 135.5, warnings: [] as { key: string; message: string }[] }
/** The server's description of the settings, a few of each group. */
export const DEFAULTS = {
  config: CONFIG, estimates: { tok_s: 135.5 }, settings: [
    { key: "targets", group: "targets", type: "list", label: "What to train", help: "Parts.", default: ["attention", "gdn"], choices: [
      { value: "attention", label: "Attention layers", help: "Behaviour." }, { value: "gdn", label: "Recurrent (GDN) layers", help: "Reading." },
      { value: "shared_expert", label: "Shared experts", help: "Style." }, { value: "lm_head", label: "Output layer (lm_head)", help: "Wrong words." }] },
    { key: "rank", group: "common", type: "int", min: 1, max: 64, label: "Rank", help: "Size of the change.", default: 16 },
    { key: "lr", group: "common", type: "number", min: 1e-7, max: 0.01, label: "Learning rate", help: "Step size.", default: 0.0001 },
    { key: "early_stop.patience", group: "advanced", type: "int", min: 0, max: 100, label: "Stop early after", help: "Checks.", default: 5 },
    { key: "init_from", group: "other", type: "version", label: "Start from version", help: "Null is the base model.", default: null },
    { key: "schedule", group: "other", type: "choice", label: "Schedule", help: "Falls.", default: "cosine", choices: [{ value: "cosine", label: "Cosine" }] },
  ],
}
export const NIGHT = { start: "23:00", end: "07:00", tz: "Asia/Ho_Chi_Minh", enabled: true, idle_min: 10 }

export const summary = (id: string, over: object = {}) => ({
  id, name: id, about: `What ${id} should do.`, state: "ready", progress: null as object | null, versions: 0, adapter: null as string | null, created: 1_790_000_000, updated: 1_790_000_500, why: null as string | null, ...over,
})
export const overview = (jobs: ReturnType<typeof summary>[], over: object = {}) => ({
  available: true, reason: null, runner: { state: "idle", job: null, why: null }, window: NIGHT, jobs, queue: [] as string[], ...over,
})
export const detail = (id: string, over: object = {}) => ({
  ...summary(id), config: CONFIG, plan: PLAN as object, versions: [] as object[],
  data: { source: "hf", repo: "org/data", revision: "c".repeat(40), rows: 1200, train: 1080, eval: 120, tokens: 640_000, train_tokens: 576_000,
    histogram: [[128, 100], [256, 420], [512, 500], [1024, 160], [2048, 20]], issues: [{ message: "Duplicates removed", count: 14 }],
    preview: [{ messages: [{ role: "user", content: "How do I reset it?" }, { role: "assistant", content: "Hold the button for ten seconds." }] }] },
  prompts: ["The printer says it is offline.", "I was charged twice."], metrics: { train: [], eval: [] }, trainer: null as object | null, log_tail: [] as string[], ...over,
})
export const REPORT = {
  eval_loss: { base: 2.114, adapter: 1.702 }, judge: { win: 24, tie: 11, loss: 5, ci: [0.34, 0.61] },
  regression: [{ name: "General questions", base: 0.91, adapter: 0.9 }, { name: "Code", base: 0.86, adapter: 0.8 }, { name: "Tool call", base: true, adapter: true }],
  samples: [{ prompt: "The printer says it is offline.", base: "Check the cable and the network.", adapter: "Sorry about that. Let us check it in two steps: first the cable, then the network name.", verdict: "win" },
    { prompt: "I was charged twice.", base: "Contact support.", adapter: "Sorry for the trouble. Send me the two dates and I will open a refund.", verdict: "tie" }],
  recommendation: "Publish as a testing adapter: better in most pairs, code checks slightly worse.", notes: null,
}
