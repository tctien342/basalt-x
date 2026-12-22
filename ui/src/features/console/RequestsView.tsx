// The Requests pane (plan Task 8): the Console's queue + recent-requests
// table, fed from the ONE state stream — no per-component feed (port of
// serve/web/console-panes.js requestsPane/queuePane, which read the same
// metrics object the bar streamed). The Task 3 overview owns the page this
// stands in for; the pane itself is stream-fed and reusable.
import { useSharedState } from "@/shell/StateStream"
import type { MetricsLive, MetricsRequest } from "@/api/types"
import { t } from "@/lib/strings"

import { readRate, realRead } from "./modelControls"

/** The live block as the stream reports it, including the multi-model rows. */
interface LiveView extends Omit<MetricsLive, "queue" | "models"> {
  models?: LiveModelRow[]
  queue?: QueueRow[]
}
interface LiveModelRow {
  model?: string | null
  state?: string
  generated?: number
  tok_s?: number
  elapsed_s?: number
}
interface QueueRow {
  api?: string
  prompt_tokens?: number
  waited_s?: number
}

const num = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v)
const fmt = (v: number | null | undefined, d = 0): string =>
  num(v) ? v.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d }) : "-"
const p2 = (n: number): string => String(n).padStart(2, "0")
const clock = (ms: number): string => {
  const d = new Date(ms)
  return `${p2(d.getHours())}:${p2(d.getMinutes())}:${p2(d.getSeconds())}`
}
const mss = (s: number): string => `${Math.floor(s / 60)}:${p2(Math.floor(s % 60))}`
const API_NAMES: Record<string, string> = { openai: "OpenAI", anthropic: "Anthropic" }
const ep = (p: string | null | undefined): string => String(p || "-").replace("/v1/", "").replace("chat/completions", "chat")
const prefixHit = (s: { reused?: number | null; prompt_tokens?: number | null }): number | null =>
  num(s.reused) && (s.prompt_tokens ?? 0) > 0 ? Math.round(((s.reused as number) / (s.prompt_tokens as number)) * 100) : null
const drafts = (s: RequestFields): boolean => num(s.drafts_offered) || num(s.draft_len)
const accept = (s: RequestFields): number | null =>
  num(s.drafts_offered) && s.drafts_offered > 20 && num(s.drafts_accepted)
    ? Math.round(((s.drafts_accepted as number) / (s.drafts_offered as number)) * 100)
    : null

/** Counts in the table read short: 16.7k, 1.2k, 167k, 1.2M (exact in the title). */
const kn = (n: number): string =>
  n >= 1e6
    ? `${(n / 1e6).toFixed(1)}M`
    : n >= 1e5
      ? `${Math.round(n / 1e3)}k`
      : n >= 1e3
        ? `${(n / 1e3).toFixed(1)}k`
        : String(Math.round(n))

interface RequestFields extends MetricsRequest {
  slot?: number
  output_tokens?: number
  decode_tok_s?: number
  duration_s?: number
  prompt_tokens?: number
  reused?: number
  prompt_ms?: number
  ttft_s?: number
  hit_rate?: number
  drafts_offered?: number
  drafts_accepted?: number
  draft_len?: number
}

interface Row {
  t: number
  id: string
  model?: string | null
  slot?: number | null
  path?: string | null
  out?: number | null
  tps?: number | null
  dur?: number | null
  finish?: string | null
  live: boolean
  r?: RequestFields
}

export function RequestsView() {
  const { frame, status } = useSharedState()
  const live = (frame?.live ?? {}) as LiveView
  const reqs = (frame?.requests ?? []) as RequestFields[]
  const multi = (frame?.models ?? []).filter((m) => m.status?.value === "loaded").length > 1
  const many = Array.isArray(live.models)

  const rows: Row[] = []
  const busy = (x: { state?: string | null }) => x.state === "reading" || x.state === "generating"
  if (many) {
    live.models
      ?.filter(busy)
      .forEach((x) =>
        rows.push({
          t: Date.now() / 1000 - (x.elapsed_s || 0),
          id: t("requests.running"),
          model: x.model,
          path: "",
          out: x.generated,
          tps: x.tok_s,
          dur: x.elapsed_s,
          live: true,
        }),
      )
  } else if (!multi && busy(live)) {
    rows.push({
      t: Date.now() / 1000 - (live.elapsed_s || 0),
      id: t("requests.running"),
      path: "",
      out: live.generated,
      tps: live.tok_s,
      dur: live.elapsed_s,
      live: true,
    })
  }
  reqs.forEach((r) =>
    rows.push({
      t: r.time ?? 0,
      id: r.id ?? "-",
      model: r.model,
      slot: r.slot,
      path: r.path,
      out: r.output_tokens,
      tps: r.decode_tok_s,
      dur: r.duration_s,
      finish: r.finish,
      live: false,
      r,
    }),
  )

  const queue = live.queue ?? []
  const queued = live.queued ?? 0
  const queueToks = queue.reduce((sum, r) => sum + (num(r.prompt_tokens) ? r.prompt_tokens : 0), 0)
  const hasDraft = reqs.some(drafts)
  const hasHit = reqs.some((r) => num(r.hit_rate))

  return (
    <section aria-label={t("topbar.requests")} className="glass-panel corner-bracket min-w-0 p-4">
      <div className="flex items-baseline justify-between gap-2">
        <h2 className="text-[15px] font-medium text-fg">{t("topbar.requests")}</h2>
        {status !== "live" ? <span className="font-mono text-[9px] uppercase tracking-[0.1em] text-fg-3">{t("ui.offline")}</span> : null}
      </div>

      {/* Queue (queuePane): what waits, how many prompt tokens, how long. */}
      <h3 className="mt-3 font-mono text-[10px] font-medium uppercase tracking-[0.08em] text-fg-3">{t("requests.queue")}</h3>
      {!queued && queue.length === 0 ? (
        <p className="mt-1.5 font-mono text-[11px] text-fg-3">{t("requests.queueEmpty")}</p>
      ) : (
        <>
          <div className="mt-1.5 flex items-baseline gap-4 font-mono text-[11px] text-fg-2">
            <span>{t("requests.promptWaiting", { n: fmt(Math.max(queued, queue.length)) })}</span>
            <span>{t("requests.tokToRead", { n: fmt(queueToks) })}</span>
          </div>
          <table className="mt-1.5 w-full font-mono text-[10px]">
            <thead>
              <tr className="text-fg-3">
                <th className="py-1 text-left font-medium">{t("requests.thApi")}</th>
                <th className="py-1 text-right font-medium">{t("requests.thPromptTok")}</th>
                <th className="py-1 text-right font-medium">{t("requests.thWaiting")}</th>
              </tr>
            </thead>
            <tbody>
              {queue.map((r, i) => (
                <tr key={i} className="border-t border-border-line/60 text-fg-2">
                  <td className="py-1">{API_NAMES[r.api ?? ""] ?? r.api ?? "-"}</td>
                  <td className="py-1 text-right tnum">{num(r.prompt_tokens) ? fmt(r.prompt_tokens) : "-"}</td>
                  <td className="py-1 text-right tnum">{mss(r.waited_s || 0)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </>
      )}

      {/* Recent requests (requestsPane): the finished table the vanilla Console showed. */}
      <h3 className="mt-4 font-mono text-[10px] font-medium uppercase tracking-[0.08em] text-fg-3">
        {t("requests.recentRequests")}
      </h3>
      {rows.length === 0 ? (
        <p className="mt-1.5 font-mono text-[11px] text-fg-3">{t("requests.noRequestsYet")}</p>
      ) : (
        <div className="mt-1.5 overflow-x-auto">
          <table className="w-full font-mono text-[10px]">
            <thead>
              <tr className="text-fg-3">
                <Th>{t("requests.thTime")}</Th>
                <Th>{t("requests.thId")}</Th>
                {many ? <Th>{t("requests.thModel")}</Th> : null}
                {multi ? <Th>{t("requests.thSlot")}</Th> : null}
                <Th>{t("requests.thEndpoint")}</Th>
                <Th right>{t("requests.thDuration")}</Th>
                <Th right>{t("requests.thPrompt")}</Th>
                <Th right>{t("requests.thCache")}</Th>
                <Th right>{t("requests.thPrefill")}</Th>
                <Th right>{t("requests.thTtft")}</Th>
                <Th right>{t("requests.thOutput")}</Th>
                <Th right>{t("requests.thRate")}</Th>
                {hasDraft ? <Th right>{t("requests.thDraft")}</Th> : null}
                {hasHit ? <Th right>{t("requests.thExperts")}</Th> : null}
              </tr>
            </thead>
            <tbody>
              {rows.map((r, i) => {
                // a request that did not simply stop is marked on its id, with the reason
                const odd = r.finish && r.finish !== "stop" ? (r.finish === "error" ? "text-err" : "text-warn") : ""
                const f = r.r
                return (
                  <tr key={`${r.id}-${i}`} className={r.live ? "bg-accent/5" : undefined}>
                    <Td>{clock(r.t * 1000)}</Td>
                    <Td className={odd}>
                      {r.id}
                      {r.finish && r.finish !== "stop" ? ` · ${r.finish}` : ""}
                    </Td>
                    {many ? <Td>{r.model || "-"}</Td> : null}
                    {multi ? <Td>{num(r.slot) ? t("requests.slotLabel", { n: (r.slot as number) + 1 }) : "-"}</Td> : null}
                    <Td>{r.live ? "-" : ep(r.path)}</Td>
                    <Td right>{num(r.dur) ? t("ui.seconds", { n: (r.dur as number).toFixed(1) }) : "-"}</Td>
                    <Td right>
                      {f && num(f.prompt_tokens) && f.prompt_tokens > 0 ? (
                        <span title={fmt(f.prompt_tokens)}>{kn(f.prompt_tokens)}</span>
                      ) : (
                        "-"
                      )}
                    </Td>
                    <Td right>{f && prefixHit(f) != null ? `${prefixHit(f)}%` : "-"}</Td>
                    <Td right>
                      {f && realRead(f) ? (
                        <span title={fmt(readRate(f), 1)}>{kn(Math.round(readRate(f)))}</span>
                      ) : (
                        "-"
                      )}
                    </Td>
                    <Td right>{f && num(f.ttft_s) ? t("ui.seconds", { n: (f.ttft_s as number).toFixed(1) }) : "-"}</Td>
                    <Td right>{num(r.out) ? <span title={fmt(r.out)}>{kn(r.out)}</span> : "-"}</Td>
                    <Td right>{num(r.tps) ? (r.tps as number).toFixed(1) : "-"}</Td>
                    {hasDraft ? <Td right>{f && accept(f) != null ? `${accept(f)}%` : "-"}</Td> : null}
                    {hasHit ? <Td right>{f && num(f.hit_rate) ? `${((f.hit_rate as number) * 100).toFixed(1)}%` : "-"}</Td> : null}
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      )}
    </section>
  )
}

function Th({ children, right }: { children: React.ReactNode; right?: boolean }) {
  return <th className={`py-1 font-medium ${right ? "text-right" : "text-left"}`}>{children}</th>
}

function Td({ children, right, className }: { children: React.ReactNode; right?: boolean; className?: string }) {
  return <td className={`py-1 tnum ${right ? "text-right" : "text-left"} ${className ?? "text-fg-2"}`}>{children}</td>
}