// The server log column: one SSE connection to /api/logs/stream (app.js's
// `stream()` ported) — resume past `after`, instance resets clear the list,
// dropped-buffer warnings, a 2 s retry, hidden-tab pause — rendered as rows
// whose WARN/ERR levels carry a word label as well as the colour.
import { useEffect, useRef, useState } from "react"

import { ApiError, api } from "@/api/client"
import type { LogLine, LogStreamFrame } from "@/api/types"
import { t, type StringKey } from "@/lib/strings"

import { fmtClock } from "./monitorModel"

type LogConnStatus = "connecting" | "live" | "offline" | "locked"

const STATUS_WORD: Record<LogConnStatus, StringKey> = {
  connecting: "ui.connecting",
  locked: "ui.apiKeyRequired",
  live: "ui.live",
  offline: "ui.disconnectedRetrying",
}

interface LogStreamState {
  lastId: number | null
  instance: string | number | null
}

export function ServerLog() {
  const [lines, setLines] = useState<LogLine[]>([])
  const [note, setNote] = useState<StringKey | null>("ui.noLogLinesYet")
  const [status, setStatus] = useState<LogConnStatus>("connecting")
  const [following, setFollowing] = useState(true)
  const listRef = useRef<HTMLDivElement | null>(null)
  const followRef = useRef(true)
  const streamState = useRef<LogStreamState>({ lastId: null, instance: null })

  useEffect(() => {
    let stopped = false
    let paused = document.hidden
    let controller: AbortController | null = null
    let retry: ReturnType<typeof setTimeout> | null = null

    const cancel = () => {
      if (retry !== null) {
        clearTimeout(retry)
        retry = null
      }
      controller?.abort()
      controller = null
    }

    const applyFrame = (frame: LogStreamFrame) => {
      const st = streamState.current
      const reset =
        frame.reset === true ||
        (st.instance !== null && frame.instance_id !== undefined && frame.instance_id !== st.instance)
      if (reset) {
        st.lastId = null
        setLines([])
      }
      if (frame.instance_id !== undefined) st.instance = frame.instance_id
      const appended: LogLine[] = []
      if (frame.dropped) {
        appended.push({ id: Date.now(), t: Date.now() / 1000, src: "srv", lvl: "warn", msg: t("ui.logLinesDropped") })
      }
      appended.push(...(frame.lines ?? []).filter((line) => st.lastId === null || line.id > st.lastId))
      if (frame.next !== undefined) st.lastId = frame.next
      if (appended.length > 0) {
        setLines((prev) => [...prev, ...appended])
        setNote(null)
      } else if (reset) {
        setNote("ui.serverRestarted")
      }
      setStatus("live")
    }

    const connect = async (): Promise<void> => {
      cancel()
      if (stopped || paused) return
      const own = (controller = new AbortController())
      try {
        setStatus("connecting")
        const stream = await api.logsStream(
          {
            after: streamState.current.lastId ?? undefined,
            instance: streamState.current.instance ?? undefined,
          },
          own.signal,
        )
        for await (const event of stream.read()) {
          if (own.signal.aborted) break
          applyFrame(JSON.parse(event.data) as LogStreamFrame)
        }
        if (!own.signal.aborted) throw new Error("Connection closed")
      } catch (err) {
        if (own.signal.aborted) return
        setStatus(err instanceof ApiError && err.status === 401 ? "locked" : "offline")
        retry = setTimeout(() => void connect(), 2000)
      }
    }

    const onVisibility = () => {
      paused = document.hidden
      if (paused) cancel()
      else void connect()
    }
    const onPageHide = () => {
      stopped = true
      cancel()
    }

    void connect()
    document.addEventListener("visibilitychange", onVisibility)
    window.addEventListener("pagehide", onPageHide)
    return () => {
      stopped = true
      cancel()
      document.removeEventListener("visibilitychange", onVisibility)
      window.removeEventListener("pagehide", onPageHide)
    }
  }, [])

  // Follow the tail while the reader sits at the bottom (the vanilla follow rule).
  useEffect(() => {
    const el = listRef.current
    if (el && followRef.current) el.scrollTop = el.scrollHeight
  }, [lines])

  const onScroll = () => {
    const el = listRef.current
    if (!el) return
    followRef.current = el.scrollHeight - el.scrollTop - el.clientHeight < 12
    setFollowing(followRef.current)
  }
  const jump = () => {
    followRef.current = true
    setFollowing(true)
    const el = listRef.current
    if (el) el.scrollTop = el.scrollHeight
  }

  return (
    <section className="glass-panel corner-bracket mon-card mon-logs" aria-label={t("static.monitor.serverLog")}>
      <div className="mon-hd">
        <b>{t("static.monitor.serverLog")}</b>
        <span className="mon-log-status" data-s={status}>
          {t(STATUS_WORD[status])}
        </span>
      </div>
      <div className="mon-loglist" ref={listRef} role="log" aria-live="off" tabIndex={0} onScroll={onScroll}>
        {lines.length === 0 ? (
          <div className="empty mon-note">{note ? t(note) : ""}</div>
        ) : (
          lines.map((line, i) => (
            <div
              key={`${line.id}-${i}`}
              className="log-entry log-arrival"
              data-level={line.lvl === "warn" || line.lvl === "err" ? line.lvl : undefined}
            >
              <time>{fmtClock(line.t)}</time>
              <span>
                {line.src ? `[${line.src}] ` : ""}
                {line.msg ?? ""}
              </span>
            </div>
          ))
        )}
      </div>
      {!following && lines.length > 0 ? (
        <button type="button" className="mon-log-jump" onClick={jump}>
          ↓
        </button>
      ) : null}
    </section>
  )
}
