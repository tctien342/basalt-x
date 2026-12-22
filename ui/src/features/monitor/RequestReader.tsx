// The request reader: kicker, timing stat strip, the Read/Tools/Request/
// Response views with the fold, the colophon and the Copy button. Behavioural
// port of serve/web/monitor.js's transcript half; the pure shaping (turns,
// stat rows, colophon segments) lives in monitorModel.ts.
import { type ReactNode, useState } from "react"
import { cn } from "cn"

import type { MonitorRequestRecord } from "@/api/types"
import { t, type StringKey } from "@/lib/strings"

import {
  FOLD,
  colophonParts,
  errorText,
  fmtClock,
  proseParts,
  requestCounts,
  statRows,
  toolCallText,
  turnsOf,
  type ReaderView,
} from "./monitorModel"
import { ModelBadges, StateChip } from "./MonitorChips"

const VIEW_LABEL: Record<ReaderView, StringKey> = {
  read: "monitor.read",
  tools: "monitor.tools",
  input: "monitor.request",
  response: "monitor.response",
}

/** Role words through the strings module (the vanilla turn roles, i18n-named). */
function roleLabel(role: string): string {
  if (role === "thinking") return t("monitor.thinking")
  if (role === "answer") return t("monitor.answer")
  if (role === "error") return t("monitor.error")
  if (role === "Tool call") return t("monitor.read.toolCall")
  if (role === "Tool result") return t("monitor.read.toolResult")
  return role
}

function startedLabel(epochSeconds: number | null | undefined): string {
  if (epochSeconds == null) return ""
  const date = new Date(epochSeconds * 1000).toLocaleDateString([], { day: "numeric", month: "short" })
  return `${date} ${fmtClock(epochSeconds)}`
}

/* ---------- one transcript turn ---------- */

interface TurnViewProps {
  role: string
  text: string
  code?: boolean
  roleClass?: string
  hot?: boolean
  caret?: boolean
  sub?: string
  keep?: boolean
  foldKey?: string
  unfolded?: ReadonlySet<string>
  onUnfold?(key: string): void
}

function TurnView({ role, text, code, roleClass, hot, caret, sub, keep, foldKey, unfolded, onUnfold }: TurnViewProps) {
  const folded = !keep && foldKey != null && text.length > FOLD && !(unfolded?.has(foldKey) ?? false)
  return (
    <div className="mon-turn">
      <div className={cn("role", roleClass, hot && "hot")}>
        {roleLabel(role)}
        {sub ? <small>{sub}</small> : null}
      </div>
      <div>
        <div className={cn("txt", folded && "fold", code && "code")}>
          {code
            ? text
            : proseParts(text).map((seg, i) =>
                seg.code ? (
                  <code key={i} className="seg-code">
                    {seg.text}
                  </code>
                ) : (
                  <span key={i}>{seg.text}</span>
                ),
              )}
          {caret ? <span className="mon-caret" aria-hidden="true" /> : null}
        </div>
        {folded && foldKey != null ? (
          <button type="button" className="mon-more" onClick={() => onUnfold?.(foldKey)}>
            {t("monitor.read.showAll", { n: text.length })}
          </button>
        ) : null}
      </div>
    </div>
  )
}

/* ---------- the Read view ---------- */

function ReadView({ d }: { d: MonitorRequestRecord }) {
  const [unfolded, setUnfolded] = useState<ReadonlySet<string>>(() => new Set<string>())
  const onUnfold = (key: string) =>
    setUnfolded((prev) => {
      const next = new Set(prev)
      next.add(key)
      return next
    })

  const turns = turnsOf(d)
  const generating = d.state === "generating"
  const counts = requestCounts(d)
  const answering = generating && !!d.output
  const calls = d.tool_calls ?? []
  const lastAsk = (turns?.length ?? 0) - 1
  const nodes: ReactNode[] = []

  if (turns == null) {
    nodes.push(
      <p key="cut" className="mon-note">
        {t("monitor.read.bodyCutShort")}
      </p>,
    )
  } else {
    turns.forEach((turn, i) => {
      nodes.push(
        <TurnView
          key={`${d.id}:t${i}`}
          role={turn.role}
          text={turn.text}
          code={turn.kind === "tool"}
          roleClass={turn.kind === "tool" ? "tool" : undefined}
          keep={i === lastAsk}
          foldKey={`${d.id}:${i}`}
          unfolded={unfolded}
          onUnfold={onUnfold}
        />,
      )
    })
  }

  if (d.error != null && errorText(d)) {
    nodes.push(<TurnView key="err" role="error" text={errorText(d)} roleClass="err" keep />)
  }

  if (d.reasoning) {
    const hot = generating && !d.output
    nodes.push(
      <TurnView
        key="think"
        role="thinking"
        text={d.reasoning}
        hot={hot}
        caret={hot}
        keep={hot}
        sub={counts.thinking != null ? `${counts.thinking} tok` : undefined}
      />,
    )
  }

  if (d.output) {
    let out = d.output
    let code = false
    if (!generating) {
      try {
        const value = JSON.parse(out) as unknown
        out = JSON.stringify(value, null, 2)
        code = typeof value === "object" && value !== null
      } catch {
        /* plain text */
      }
    }
    nodes.push(<TurnView key="out" role="answer" text={out} code={code} hot={answering} caret={answering} keep />)
  }

  calls.forEach((call, i) => {
    const last = i === calls.length - 1 && generating && !d.output
    nodes.push(
      <TurnView
        key={`call${i}`}
        role="Tool call"
        text={toolCallText(call.name, call.arguments)}
        code
        roleClass={last ? "tool hot" : "tool"}
        hot={last}
        caret={last}
        keep={last}
        sub={call.id}
      />,
    )
  })

  if (!d.output && calls.length === 0 && d.reasoning == null) {
    if (d.state === "queued" || d.state === "generating") {
      nodes.push(
        <div key="waiting" className="mon-turn">
          <div className="role hot">{d.state ?? ""}</div>
          <p className="mon-note">{t("monitor.read.waitingFirstToken")}</p>
        </div>,
      )
    } else if (d.error == null) {
      nodes.push(
        <div key="none" className="mon-turn">
          <div className="role">{roleLabel("answer")}</div>
          <p className="mon-note">{t("monitor.read.noTextRecorded")}</p>
        </div>,
      )
    }
  }

  if (d.output_truncated || d.reasoning_truncated || d.tool_calls_truncated) {
    nodes.push(
      <p key="trunc" className="mon-note">
        {t("monitor.read.viewTruncated")}
      </p>,
    )
  }

  return <div className="mon-tx">{nodes}</div>
}

/* ---------- the Tools view ---------- */

function ToolsView({ d }: { d: MonitorRequestRecord }) {
  const tools = d.tools ?? []
  if (tools.length === 0) {
    return <p className="mon-note">{t("monitor.tools.noTools")}</p>
  }
  return (
    <div className="mon-tools">
      {tools.map((tool) => (
        <section key={tool.name ?? ""}>
          <h3>{tool.name ?? "tool"}</h3>
          {tool.description ? <p>{tool.description}</p> : null}
          {tool.params?.length ? (
            <dl>
              {tool.params.map((p) => (
                <div key={p.name ?? ""}>
                  <dt>{p.name ?? ""}</dt>
                  <dd>
                    <span>
                      {[p.type, p.required ? t("monitor.tools.required") : t("monitor.tools.optional")]
                        .filter(Boolean)
                        .join(" · ")}
                    </span>
                    {p.description ?? ""}
                  </dd>
                </div>
              ))}
            </dl>
          ) : (
            <p className="none">{t("monitor.tools.noParameters")}</p>
          )}
        </section>
      ))}
    </div>
  )
}

/* ---------- the Request/Response raw views ---------- */

function RawView({ d, view }: { d: MonitorRequestRecord; view: ReaderView }) {
  if (view === "input") {
    return (
      <>
        <p className="mon-note">
          {t("monitor.request.bodyAsArrived")}
          {d.input_truncated ? t("monitor.request.cutShortNote") : ""}.
        </p>
        <pre className="mon-raw">{d.input ?? ""}</pre>
      </>
    )
  }
  if (!d.response) {
    return (
      <p className="mon-note">
        {d.stream ? t("monitor.request.streamedNoSingleBody") : t("monitor.request.writtenWhenRequestFinishes")}
      </p>
    )
  }
  let body = d.response
  try {
    body = JSON.stringify(JSON.parse(body) as unknown, null, 2)
  } catch {
    /* as sent */
  }
  return (
    <>
      <p className="mon-note">
        {t("monitor.request.jsonBody")}
        {d.response_truncated ? t("monitor.request.cutShortNote") : ""}.
      </p>
      <pre className="mon-raw">{body}</pre>
    </>
  )
}

/* ---------- the reader shell ---------- */

export interface RequestReaderProps {
  detail: MonitorRequestRecord | undefined
  /** Rows exist but nothing is picked — the vanilla hint, wide screens only. */
  emptyHint: boolean
  view: ReaderView
  onView(view: ReaderView): void
  copyLabel: string
  onCopy(): void
  phone: boolean
  /** The narrow-screen overlay is open (a picked request, full width). */
  open: boolean
  onBack(): void
  /** The engine model name: the variant badge split base (src/lib/variants). */
  modelBase: string
}

export const READER_VIEW_ORDER: readonly ReaderView[] = ["read", "tools", "input", "response"]

export function RequestReader({
  detail,
  emptyHint,
  view,
  onView,
  copyLabel,
  onCopy,
  phone,
  open,
  onBack,
  modelBase,
}: RequestReaderProps) {
  const d = detail
  return (
    <article className={cn("glass-panel mon-card mon-read", open && "open")} aria-label={t("monitor.reader")}>
      {phone ? (
        <button type="button" className="mon-back" onClick={onBack}>
          {t("monitor.back")}
        </button>
      ) : null}
      {!d ? (
        <div className="mon-none">{emptyHint ? t("monitor.detail.pickARequest") : ""}</div>
      ) : (
        <div className="mon-page">
          <div className="mon-kick">
            <span>
              <b>POST {d.path ?? ""}</b>
            </span>
            <span>
              <ModelBadges model={d.model} base={modelBase} />
            </span>
            <span>{startedLabel(d.started_at)}</span>
            <span>
              <StateChip state={d.state} httpStatus={d.http_status} />
            </span>
          </div>

          <dl className="mon-side">
            {statRows(d).map((row) => (
              <div key={row.label}>
                <dt>{row.label}</dt>
                <dd className={row.tone} title={row.tip}>
                  {row.value}
                  {row.small ? <small>{row.small}</small> : null}
                </dd>
              </div>
            ))}
          </dl>

          <nav className="mon-tabs" aria-label={t("monitor.tabs")}>
            <div role="tablist">
              {READER_VIEW_ORDER.map((v) => (
                <button
                  key={v}
                  type="button"
                  role="tab"
                  aria-selected={v === view}
                  onClick={() => onView(v)}
                >
                  {t(VIEW_LABEL[v])}
                  {v === "tools" && d.tools?.length ? ` (${d.tools.length})` : ""}
                </button>
              ))}
            </div>
            <span className="grow" />
            <button type="button" className="mon-copy" onClick={onCopy} aria-keyshortcuts="c">
              {copyLabel}
            </button>
          </nav>

          {view === "read" ? <ReadView d={d} /> : view === "tools" ? <ToolsView d={d} /> : <RawView d={d} view={view} />}

          <p className="mon-colo">
            {colophonParts(d).map((seg, i) =>
              seg.strong ? <b key={i}>{seg.text}</b> : <span key={i}>{seg.text}</span>,
            )}
          </p>
        </div>
      )}
    </article>
  )
}
