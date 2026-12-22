/**
 * The test card (plan Task 6 step 3, port of the vanilla #al-test panel):
 * pick a served alias, stream /v1/chat/completions into it, optionally side
 * by side with the base alias, and fill the prompt box from generated test
 * prompts. Replies render through the md view (src/lib/md.ts) with the
 * reasoning collapsed behind a "Reasoning" disclosure; an empty stream is an
 * error; Stop aborts; Clear resets the logs and histories.
 */

import { useEffect, useRef, useState, type Dispatch, type SetStateAction } from "react"

import { ApiError, api } from "@/api/client"
import type { ChatMessage } from "@/api/types"
import { Button } from "@/components/ui/button"
import { Checkbox } from "@/components/ui/checkbox"
import { createView } from "@/lib/md"
import { t } from "@/lib/strings"
import { cn } from "cn"

import { testAliases, type AliasRow } from "./domain"

interface Bubble {
  id: number
  kind: "user" | "assistant"
  text: string
  reasoning: string
}

interface StreamChunk {
  error?: { message?: string }
  choices?: { delta?: { content?: string; reasoning_content?: string; reasoning?: string } }[]
}

function messageOf(error: unknown): string {
  if (error instanceof ApiError) return error.message
  return error instanceof Error ? error.message : String(error)
}

/** An assistant reply: markdown via md.ts, reasoning collapsed when present. */
function AssistantBubble({ text, reasoning }: { text: string; reasoning: string }) {
  const answerRef = useRef<HTMLDivElement>(null)
  const thinkRef = useRef<HTMLDivElement>(null)
  const answerView = useRef<ReturnType<typeof createView> | null>(null)
  const thinkView = useRef<ReturnType<typeof createView> | null>(null)

  useEffect(() => {
    if (!answerRef.current) return
    answerView.current ??= createView(answerRef.current)
    answerView.current.update(text)
  }, [text])

  useEffect(() => {
    if (!thinkRef.current || !reasoning) return
    thinkView.current ??= createView(thinkRef.current)
    thinkView.current.update(reasoning)
  }, [reasoning])

  return (
    <div className="flex min-w-0 flex-col gap-2 [overflow-wrap:anywhere]">
      {reasoning && (
        <details>
          <summary className="w-fit cursor-pointer list-none font-sans text-[10px] font-medium uppercase tracking-[0.06em] text-fg-3 hover:text-fg-2">
            {t("aliases.thinking")}
          </summary>
          <div ref={thinkRef} className="md mt-1 text-xs leading-relaxed" />
        </details>
      )}
      <div ref={answerRef} className="md text-xs leading-relaxed" />
    </div>
  )
}

function LogColumn({ title, bubbles, logRef, empty }: { title: string; bubbles: Bubble[]; logRef: React.RefObject<HTMLDivElement | null>; empty: string }) {
  useEffect(() => {
    const el = logRef.current
    if (el) el.scrollTop = el.scrollHeight
  }, [bubbles, logRef])
  return (
    <div className="flex min-w-0 flex-col overflow-hidden rounded-lg border border-border-line bg-surface-2">
      <div className="border-b border-border-line/60 bg-surface px-3 py-1.5 font-mono text-[10px] uppercase tracking-[0.05em] text-fg-2">{title}</div>
      <div ref={logRef} className="flex max-h-[440px] min-h-[160px] flex-col gap-2 overflow-auto p-3">
        {bubbles.length === 0 ? (
          <p className="m-auto max-w-[30ch] text-center font-mono text-[11px] leading-relaxed text-fg-3">{empty}</p>
        ) : (
          bubbles.map((b) =>
            b.kind === "user" ? (
              <div key={b.id} className="w-fit max-w-full self-end whitespace-pre-wrap rounded-md border border-border-line bg-surface-3 px-2.5 py-1.5 text-xs leading-relaxed text-fg">
                {b.text}
              </div>
            ) : (
              <AssistantBubble key={b.id} text={b.text} reasoning={b.reasoning} />
            ),
          )
        )}
      </div>
    </div>
  )
}

export function TestCard({ rows, base }: { rows: AliasRow[]; base: string }) {
  const [alias, setAlias] = useState("")
  const [compare, setCompare] = useState(false)
  const [prompts, setPrompts] = useState<string[]>([])
  const [busy, setBusy] = useState(false)
  const [status, setStatus] = useState<{ text: string; bad: boolean } | null>(null)
  const [aliasLog, setAliasLog] = useState<Bubble[]>([])
  const [baseLog, setBaseLog] = useState<Bubble[]>([])
  const ctlRef = useRef<AbortController | null>(null)
  const idRef = useRef(0)
  const histRef = useRef<Record<string, ChatMessage[]>>({})
  const baseHistRef = useRef<ChatMessage[]>([])
  const tempRef = useRef<HTMLInputElement>(null)
  const aliasLogRef = useRef<HTMLDivElement>(null)
  const baseLogRef = useRef<HTMLDivElement>(null)

  const candidates = testAliases(rows)

  // Keep a testable alias selected; reset the histories when the selection moves
  // (vanilla drawTest + selectTestAlias). Keyed on the name list: the array
  // identity changes every render, and an empty registry must not loop.
  const namesKey = candidates.map((a) => a.name).join(",")
  useEffect(() => {
    if (candidates.some((a) => a.name === alias)) return
    const pick = candidates.find((a) => !a.protected) ?? candidates[0]
    const next = pick?.name ?? ""
    if (next === alias) return // nothing to pick (an empty registry keeps "")
    setAlias(next)
    setAliasLog([])
    setBaseLog([])
    histRef.current = {}
    baseHistRef.current = []
    // candidates is derived; namesKey carries its identity
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [namesKey, alias])

  function selectTestAlias(name: string) {
    setAlias(name)
    setAliasLog([])
    setBaseLog([])
    histRef.current = {}
    baseHistRef.current = []
  }

  async function streamOne(model: string, prompt: string, hist: ChatMessage[], signal: AbortSignal, setLog: Dispatch<SetStateAction<Bubble[]>>): Promise<string> {
    const tempRaw = parseFloat(tempRef.current?.value ?? "")
    const temp = Number.isFinite(tempRaw) ? Math.min(2, Math.max(0, tempRaw)) : 0.7
    const stream = await api.chat.stream(
      { model, messages: [...hist, { role: "user", content: prompt }], temperature: temp, max_tokens: 1024, reasoning_effort: "none" },
      signal,
    )
    const bubbleId = ++idRef.current
    setLog((prev) => [...prev, { id: bubbleId, kind: "assistant", text: "", reasoning: "" }])
    let content = ""
    let reasoning = ""
    let timer: ReturnType<typeof setTimeout> | null = null
    const flush = () => {
      timer = null
      setLog((prev) => prev.map((b) => (b.id === bubbleId ? { ...b, text: content, reasoning } : b)))
    }
    try {
      for await (const ev of stream.read()) {
        if (!ev.data) continue
        let j: StreamChunk
        try {
          j = JSON.parse(ev.data)
        } catch {
          continue
        }
        if (j.error) throw new Error(j.error.message || "stream error")
        const ch = j.choices?.[0]
        if (!ch) continue
        const x = ch.delta ?? {}
        reasoning += x.reasoning_content || x.reasoning || ""
        content += x.content || ""
        if (!timer) timer = setTimeout(flush, 50) // the vanilla 50 ms tail re-render
      }
    } finally {
      stream.close()
      if (timer) clearTimeout(timer)
      flush()
    }
    if (!content && !reasoning) throw new Error(t("aliases.emptyReply"))
    hist.push({ role: "user", content: prompt }, { role: "assistant", content })
    return content
  }

  async function runPrompt(prompt: string) {
    const text = String(prompt || "").trim()
    if (!text || busy) return
    if (!alias) {
      setStatus({ text: t("aliases.pickAlias"), bad: true })
      return
    }
    const cmp = compare
    if (cmp && !base) {
      setStatus({ text: t("aliases.noBase"), bad: true })
      return
    }
    setBusy(true)
    const ctl = new AbortController()
    ctlRef.current = ctl
    setStatus({ text: t("aliases.thinkingStatus"), bad: false })
    const userBubble: Bubble = { id: ++idRef.current, kind: "user", text, reasoning: "" }
    setAliasLog((prev) => [...prev, userBubble])
    if (cmp) setBaseLog((prev) => [...prev, { ...userBubble }])
    const aliasHist = histRef.current[alias] ?? (histRef.current[alias] = [])
    const jobs: Promise<unknown>[] = [streamOne(alias, text, aliasHist, ctl.signal, setAliasLog)]
    if (cmp) jobs.push(streamOne(base, text, baseHistRef.current, ctl.signal, setBaseLog))
    try {
      const results = await Promise.allSettled(jobs)
      const bad = results.find((r) => r.status === "rejected")
      if (bad && bad.status === "rejected" && bad.reason instanceof Error && bad.reason.name !== "AbortError") {
        ctl.abort()
        throw bad.reason
      }
      setStatus({ text: bad ? t("aliases.stopped") : t("aliases.done"), bad: false })
    } catch (e) {
      const aborted = e instanceof Error && e.name === "AbortError"
      setStatus({ text: aborted ? t("aliases.stopped") : messageOf(e), bad: !aborted })
    } finally {
      setBusy(false)
      ctlRef.current = null
    }
  }

  async function generatePrompts() {
    if (busy) return
    if (!alias) {
      setStatus({ text: t("aliases.pickAlias"), bad: true })
      return
    }
    setStatus({ text: t("aliases.generating"), bad: false })
    try {
      const data = (await api.lora.testPrompts({ name: alias, n: 5 })) as { prompts?: string[]; base?: string }
      setPrompts(data.prompts ?? [])
      const n = data.prompts?.length ?? 0
      setStatus({ text: n ? t("aliases.promptsReady", { n, base: data.base ?? "" }) : t("aliases.noPrompts"), bad: n === 0 })
    } catch (e) {
      setStatus({ text: messageOf(e), bad: true })
    }
  }

  function clearTest() {
    ctlRef.current?.abort()
    setBusy(false)
    ctlRef.current = null
    setPrompts([])
    setAliasLog([])
    setBaseLog([])
    histRef.current = {}
    baseHistRef.current = []
    setStatus(null)
  }

  return (
    <section aria-label={t("aliases.test")} className="glass-panel corner-bracket overflow-hidden">
      <div className="flex items-baseline gap-2 border-b border-border-line/60 px-4 py-2.5">
        <b className="text-sm font-medium text-fg">{t("aliases.test")}</b>
        <span className="font-mono text-[10px] text-fg-3">{t("aliases.testMeta")}</span>
      </div>

      <div className="flex flex-wrap items-end gap-3 border-b border-border-line/40 px-4 py-3">
        <label className="flex flex-col gap-1.5">
          <span className="text-[10px] font-medium uppercase tracking-[0.04em] text-fg-3">{t("aliases.col.alias")}</span>
          <select
            aria-label={t("aliases.col.alias")}
            className="h-8 min-w-[190px] rounded-md border border-border-line bg-surface-2 px-2 text-xs text-fg"
            value={alias}
            onChange={(e) => selectTestAlias(e.target.value)}
          >
            {candidates.map((a) => (
              <option key={a.name} value={a.name}>
                {`${a.name}${a.protected ? t("aliases.protectedTag") : ""}`}
              </option>
            ))}
          </select>
        </label>
        <label className="flex h-8 cursor-pointer items-center gap-2">
          <Checkbox checked={compare} onCheckedChange={(v) => setCompare(v === true)} />
          <span className="text-xs text-fg-2">{t("aliases.compare")}</span>
        </label>
        <label className="flex flex-col gap-1.5">
          <span className="text-[10px] font-medium uppercase tracking-[0.04em] text-fg-3">{t("aliases.temp")}</span>
          <input
            ref={tempRef}
            type="number"
            min={0}
            max={2}
            step={0.1}
            defaultValue={0.7}
            className="tnum h-8 w-[78px] rounded-md border border-border-line bg-surface-2 px-2 text-right font-mono text-[11px] text-fg"
          />
        </label>
        <Button variant="outline" size="sm" disabled={busy || !alias} onClick={() => void generatePrompts()}>
          {t("aliases.genPrompts")}
        </Button>
        <Button variant="outline" size="sm" onClick={clearTest}>
          {t("aliases.clear")}
        </Button>
      </div>

      {prompts.length > 0 && (
        <div className="grid gap-1.5 border-b border-border-line/40 px-4 py-3">
          <div className="text-[10px] font-medium uppercase tracking-[0.04em] text-fg-3">{t("aliases.prompts")}</div>
          <div className="flex flex-wrap gap-1.5">
            {prompts.map((p, i) => (
              <Button key={i} variant="outline" size="sm" className="max-w-[40ch] truncate font-normal" title={t("aliases.runPrompt")} onClick={() => void runPrompt(p)}>
                {p}
              </Button>
            ))}
          </div>
        </div>
      )}

      <TestForm busy={busy} hasAlias={!!alias} onSubmit={runPrompt} onStop={() => ctlRef.current?.abort()} />

      <div role="status" aria-live="polite" className={cn("min-h-[22px] px-4 pt-2 font-mono text-[10px]", status?.bad ? "text-err" : "text-fg-3")}>
        {status?.text ?? ""}
      </div>

      <div className={cn("grid gap-2 p-4", compare && "md:grid-cols-2")}>
        <LogColumn title={t("aliases.aliasCol", { name: alias || "-" })} bubbles={aliasLog} logRef={aliasLogRef} empty={t("aliases.logEmpty")} />
        {compare && <LogColumn title={t("aliases.baseCol", { name: base || "-" })} bubbles={baseLog} logRef={baseLogRef} empty={t("aliases.logEmpty")} />}
      </div>
    </section>
  )
}

/** The prompt form: Enter sends (Shift+Enter newlines), Stop aborts. */
function TestForm({ busy, hasAlias, onSubmit, onStop }: { busy: boolean; hasAlias: boolean; onSubmit(prompt: string): void; onStop(): void }) {
  const [text, setText] = useState("")
  const send = () => {
    const value = text
    setText("")
    onSubmit(value)
  }
  return (
    <form
      className="flex items-start gap-2 px-4 py-3"
      onSubmit={(e) => {
        e.preventDefault()
        send()
      }}
      onKeyDown={(e) => {
        if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
          e.preventDefault()
          if (!busy) send()
        }
      }}
    >
      <textarea
        rows={2}
        aria-label={t("aliases.promptPh")}
        placeholder={t("aliases.promptPh")}
        value={text}
        onChange={(e) => setText(e.target.value)}
        className="min-w-0 flex-1 rounded-md border border-border-line bg-surface-2 px-2.5 py-2 text-xs leading-relaxed text-fg placeholder:text-fg-3"
      />
      <Button type="submit" variant="default" size="sm" disabled={busy || !hasAlias}>
        {t("aliases.send")}
      </Button>
      {busy && (
        <Button type="button" variant="outline" size="sm" onClick={onStop}>
          {t("aliases.stop")}
        </Button>
      )}
    </form>
  )
}
