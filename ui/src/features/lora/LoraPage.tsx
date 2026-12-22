/**
 * The LoRA tab (plan Task 6 step 1, port of serve/web/lora.js + the legacy
 * #view-lora markup): the adapter library with a Served/All switch, check for
 * updates, add adapter (FormSheet), update behind ConfirmDialog (the
 * hidden-alias check-then-switch text; the old version stays on failure),
 * load/unload inline, and the operation strip.
 *
 * Polling: the shared "lora" resource at 5 s, 1 s while an operation runs —
 * the gate function closes over the op state the fetcher itself records, so
 * the cadence switches on the same settle the vanilla tick() uses.
 */

import { useEffect, useRef, useState } from "react"

import { ApiError } from "@/api/client"
import { api } from "@/api/client"
import { ConfirmDialog } from "@/components/ConfirmDialog"
import { Button } from "@/components/ui/button"
import { usePoll } from "@/lib/usePoll"
import { t } from "@/lib/strings"
import { cn } from "cn"

import { AdapterTable } from "./AdapterTable"
import { AddAdapterForm } from "./AddAdapterForm"
import { isOpRunning, visibleRows, type AddAdapterBody, type LoraAdapter, type LoraListData } from "./domain"
import { OperationStrip } from "./OperationStrip"

type Mode = "served" | "all"

interface Notice {
  text: string
  bad: boolean
}

function messageOf(error: unknown): string {
  if (error instanceof ApiError) return error.message
  return error instanceof Error ? error.message : String(error)
}

export default function LoraPage() {
  const [mode, setMode] = useState<Mode>("served")
  const [addOpen, setAddOpen] = useState(false)
  const [updateTarget, setUpdateTarget] = useState<LoraAdapter | null>(null)
  const [notice, setNotice] = useState<Notice | null>(null)
  const opRunning = useRef(false)

  // The fetcher records the op state BEFORE the settle reads the cadence —
  // the same ordering the vanilla refresh()/tick() pair has.
  async function fetchLora(): Promise<LoraListData> {
    const data = await api.lora.list()
    opRunning.current = isOpRunning(data.operation)
    return data as LoraListData
  }

  const poll = usePoll("lora", fetchLora, { intervalMs: () => (opRunning.current ? 1_000 : 5_000) })

  const data = poll.data
  const rows = data?.adapters ?? []
  const busy = isOpRunning(data?.operation)
  const shown = visibleRows(rows, mode)

  // The resting status line (vanilla draw()): engine down wins, else the last
  // check time. Action notices surface until the next refresh recomputes.
  useEffect(() => {
    if (poll.error) {
      setNotice({ text: poll.error instanceof ApiError && poll.error.status === 404 ? t("lora.none") : messageOf(poll.error), bad: true })
      return
    }
    if (!data) return
    if (!data.engine_up && rows.length > 0) setNotice({ text: t("lora.engineDown"), bad: true })
    else if (data.checked_at != null) setNotice({ text: t("lora.checked", { when: String(data.checked_at) }), bad: false })
    else setNotice(null)
    // rows.length is derived from data; data is the trigger
  }, [data, poll.error])

  async function runPost(post: () => Promise<unknown>, what: string): Promise<boolean> {
    try {
      await post()
      setNotice({ text: what, bad: false })
      return true
    } catch (error) {
      setNotice({ text: `${what}: ${messageOf(error)}`, bad: true })
      return false
    }
  }

  const refreshSoon = () => poll.refresh()

  async function act(a: LoraAdapter, verb: "load" | "unload") {
    const ok = await runPost(() => api.lora.adapter(a.id, verb), verb === "load" ? t("lora.verbLoad", { id: a.id }) : t("lora.verbUnload", { id: a.id }))
    if (ok) refreshSoon()
  }

  async function checkForUpdates() {
    const ok = await runPost(() => api.lora.check(), t("lora.checking"))
    if (ok) refreshSoon()
  }

  async function submitAdd(body: AddAdapterBody): Promise<boolean> {
    const ok = await runPost(() => api.lora.add(body), t("lora.adding", { id: body.id ?? "" }))
    if (ok) refreshSoon()
    return ok
  }

  const checkDisabled = busy || (!data?.engine_up && rows.length === 0)

  return (
    <section aria-label={t("shell.tab.lora")} className="flex flex-col gap-3">
      <div className="flex flex-wrap items-center gap-3">
        <div role="group" aria-label={t("lora.show")} className="inline-flex gap-0.5 rounded-md border border-border-line bg-surface-2 p-0.5">
          {(["served", "all"] as const).map((m) => (
            <button
              key={m}
              type="button"
              aria-pressed={mode === m}
              onClick={() => setMode(m)}
              className={cn(
                "rounded px-2.5 py-1 text-xs font-medium transition-colors",
                mode === m ? "bg-surface text-fg shadow-[0_0_0_1px_var(--border-line)]" : "text-fg-2 hover:text-fg",
              )}
            >
              {t(m === "served" ? "lora.modeServed" : "lora.modeAll")}
            </button>
          ))}
        </div>
        <span className="tnum rounded border border-border-line px-2 py-0.5 font-mono text-[11px] text-fg-2">
          {shown.length} / {rows.length}
        </span>
        <span role="status" aria-live="polite" className={cn("min-w-0 break-words font-mono text-[11px]", notice?.bad ? "text-err" : "text-fg-3")}>
          {notice?.text ?? ""}
        </span>
        <span className="grow" />
        <Button variant="outline" size="sm" disabled={checkDisabled} onClick={checkForUpdates}>
          {t("lora.check")}
        </Button>
        <Button variant="default" size="sm" onClick={() => setAddOpen(true)}>
          {t("lora.add")}
        </Button>
      </div>

      <OperationStrip op={data?.operation} />

      <AddAdapterForm open={addOpen} onOpenChange={setAddOpen} busy={busy} onSubmit={submitAdd} />

      {shown.length > 0 ? (
        <AdapterTable rows={shown} busy={busy} handlers={{ onUpdate: setUpdateTarget, onLoad: (a) => act(a, "load"), onUnload: (a) => act(a, "unload") }} />
      ) : (
        <section className="glass-panel corner-bracket p-4 font-mono text-xs text-fg-3">{t("lora.empty")}</section>
      )}

      <ConfirmDialog
        open={updateTarget != null}
        onOpenChange={(open) => {
          if (!open) setUpdateTarget(null)
        }}
        title={updateTarget ? t("lora.updateQ", { id: updateTarget.id }) : ""}
        description={
          updateTarget
            ? t("lora.confirm", {
                id: updateTarget.id,
                from: String(updateTarget.revision ?? "").slice(0, 8) || "-",
                to: String(updateTarget.update?.latest ?? "").slice(0, 8) || "-",
              })
            : undefined
        }
        confirmLabel={t("lora.confirmUpdate")}
        onConfirm={() => {
          const a = updateTarget
          if (!a) return
          void runPost(() => api.lora.adapter(a.id, "update"), t("lora.verbUpdate", { id: a.id })).then((ok) => {
            if (ok) refreshSoon()
          })
        }}
      />
    </section>
  )
}
