// The model control in the top bar (plan Task 8, port of serve/web/topbar.js):
// the model's name + status word on the button, and the menu that loads
// (POST v1/load), unloads (POST v1/unload), sleeps and wakes each model. One
// POST per click; the control says so until the models list shows it took; a
// failed post restores the controls and the bar says so for 8 s. The rules
// live in modelControls.ts (pure, tested); this file is markup + state.
import { useEffect, useRef, useState } from "react"
import { IconCheck, IconCopy, IconEye, IconMoon, IconPower, IconVideo } from "@tabler/icons-react"
import { cn } from "cn"

import { api } from "@/api/client"
import type { MetricsLive } from "@/api/types"
import { Button } from "@/components/ui/button"
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover"
import { t } from "@/lib/strings"
import { useSharedState } from "@/shell/StateStream"

import {
  barView,
  controlPathFor,
  kt,
  rowView,
  rowWord,
  settleTook,
  type ControlPath,
  type FailedControl,
  type PendingControl,
  type RowAction,
  type StateModel,
} from "./modelControls"

export function ModelMenu() {
  const { frame, status } = useSharedState()
  const [open, setOpen] = useState(false)
  const [pending, setPending] = useState<PendingControl | null>(null)
  const [failed, setFailed] = useState<FailedControl | null>(null)
  const [copiedModel, setCopiedModel] = useState<string | null>(null)
  // The vanilla bar kept the last name across offline reads (lastName).
  const lastNameRef = useRef("")
  const copyTimer = useRef<ReturnType<typeof setTimeout> | null>(null)

  // A pending control settles when the models list shows it took (or the post
  // answered ok and the next reading arrives) — vanilla `settle`.
  useEffect(() => {
    if (!pending || !frame?.models) return
    if (pending.ok || settleTook(pending, frame.models)) setPending(null)
  }, [frame, pending])

  // The failed message lives 8 s (vanilla `failed.until`); frames alone would
  // expire it up to a second late.
  useEffect(() => {
    if (!failed) return
    const id = setTimeout(() => setFailed(null), Math.max(0, failed.until - Date.now()))
    return () => clearTimeout(id)
  }, [failed])

  useEffect(
    () => () => {
      if (copyTimer.current) clearTimeout(copyTimer.current)
    },
    [],
  )

  const view = barView({
    frame,
    locked: status === "locked",
    seen: status !== "connecting",
    pending,
    failed,
    now: Date.now(),
    lastName: lastNameRef.current,
  })
  if (view.name) lastNameRef.current = view.name

  function control(path: ControlPath, id: string): void {
    if (pending) return
    const p: PendingControl = { path, id, ok: false }
    setPending(p)
    const call =
      path === "v1/load"
        ? api.control.load(id)
        : path === "v1/unload"
          ? api.control.unload(id)
          : path === "sleep"
            ? api.control.sleep(id)
            : api.control.wake(id)
    call
      .then(() => setPending((cur) => (cur === p ? { ...p, ok: true } : cur)))
      .catch((error: unknown) => {
        setPending((cur) => (cur === p ? null : cur))
        setFailed({ path, message: error instanceof Error ? error.message : String(error), until: Date.now() + 8000 })
      })
  }

  function runRow(act: RowAction, m: StateModel): void {
    setOpen(false) // the menu closes and the post goes
    control(controlPathFor(act, m), m.id)
  }

  function copyName(id: string): void {
    const done = () => {
      setCopiedModel(id)
      if (copyTimer.current) clearTimeout(copyTimer.current)
      copyTimer.current = setTimeout(() => setCopiedModel(null), 1500)
    }
    void (async () => {
      try {
        if (navigator.clipboard && window.isSecureContext) {
          await navigator.clipboard.writeText(id)
          done()
          return
        }
      } catch {
        /* fall through to the textarea path */
      }
      const ta = document.createElement("textarea")
      ta.value = id
      ta.style.cssText = "position:fixed;opacity:0"
      document.body.append(ta)
      ta.select()
      let ok = false
      try {
        ok = document.execCommand("copy")
      } catch {
        ok = false
      }
      ta.remove()
      if (ok) done()
    })()
  }

  const disabled = view.off || view.models.length === 0
  return (
    <Popover open={open} onOpenChange={setOpen}>
      <PopoverTrigger asChild>
        <Button
          variant="outline"
          size="sm"
          disabled={disabled}
          title={view.tip || undefined}
          className={cn(
            "max-w-[240px] gap-[7px] font-mono text-[10px] font-medium uppercase tracking-[0.08em]",
            view.icon === "ready" && "border-ok/50", // ready: the picker's outline turns green (the word stays as its label)
          )}
        >
          <span className={cn("truncate normal-case tracking-normal", view.off && "text-fg-3")}>
            {view.name || (view.off ? lastNameRef.current : t("topbar.selectModel")) || t("topbar.selectModel")}
          </span>
          {view.icon === "zzz" ? (
            <span role="img" aria-label={view.word} title={view.word} className="text-fg-2">
              <IconMoon className="size-3" />
            </span>
          ) : view.word ? (
            <span className={cn("truncate normal-case tracking-normal", view.s === "offline" ? "text-err" : view.s === "loading" ? "text-info" : "text-fg-2")}>
              {view.off ? `· ${view.word}` : view.word}
            </span>
          ) : null}
        </Button>
      </PopoverTrigger>
      <PopoverContent align="start" className="w-[330px] gap-0 p-1.5" aria-label={t("topbar.models")}>
        <div className="flex flex-col" role="dialog" aria-label={t("topbar.models")}>
          {view.models.map((m) => (
            <ModelRow
              key={m.id}
              model={m}
              pending={pending}
              busy={view.busy}
              live={view.live}
              copied={copiedModel === m.id}
              onCopy={() => copyName(m.id)}
              onRow={runRow}
            />
          ))}
        </div>
      </PopoverContent>
    </Popover>
  )
}

function ModelRow({
  model: m,
  pending,
  busy,
  live,
  copied,
  onCopy,
  onRow,
}: {
  model: StateModel
  pending: PendingControl | null
  busy: boolean
  live: MetricsLive
  copied: boolean
  onCopy(): void
  onRow(act: RowAction, m: StateModel): void
}) {
  const r = rowView(m, { busy, live, pending })
  const statusWord = m.status?.error || rowWord(m)
  const more = [
    m.basalt?.kv ? `${t("topbar.factKv")} ${m.basalt.kv}` : "",
    m.basalt?.slots ? `${m.basalt.slots} ${t("topbar.factSlots")}` : "",
  ]
    .filter(Boolean)
    .join(" · ")
  const ins = [...(m.architecture?.input_modalities ?? []), ...(m.basalt?.video ? ["video"] : [])]
  const facts = [
    m.context_length ? kt(m.context_length) : "",
    m.basalt?.gpus ? `${m.basalt.gpus} ${t(m.basalt.gpus > 1 ? "topbar.factGpus" : "topbar.factGpu")}` : "",
  ].filter(Boolean)
  return (
    <div
      role="group"
      title={[m.id, statusWord, more].filter(Boolean).join("\n")}
      aria-label={`${m.id}, ${statusWord}`}
      className="flex items-center gap-1.5 rounded-[7px] px-1.5 py-1.5 hover:bg-surface-2"
    >
      {/* The name button copies the id; "Copied" lies over the facts line,
          which keeps its place, so the row does not move. */}
      <button
        type="button"
        onClick={onCopy}
        title={t("topbar.copyModelTitle")}
        aria-label={`${m.id}, ${t("topbar.copyModelTitle")}`}
        className="relative min-w-0 flex-1 rounded px-1 py-0.5 text-left"
      >
        <span className="flex items-center gap-1.5">
          <span className="truncate font-mono text-[11px] text-fg">{m.id}</span>
          <i className={cn("shrink-0 not-italic", copied ? "text-accent" : "text-fg-3")}>
            {copied ? <IconCheck className="size-3" /> : <IconCopy className="size-3" />}
          </i>
        </span>
        {(facts.length > 0 || ins.length > 0) && (
          <span className={cn("mt-0.5 flex items-center gap-2 font-mono text-[9px] text-fg-3", copied && "invisible")}>
            {facts.map((f) => (
              <span key={f}>{f}</span>
            ))}
            {ins.includes("image") || ins.includes("video") ? (
              <span className="flex items-center gap-1">
                {ins.includes("image") ? (
                  <i title={t("topbar.factVision")} className="not-italic">
                    <IconEye className="size-3" />
                  </i>
                ) : null}
                {ins.includes("video") ? (
                  <i title={t("topbar.factVideo")} className="not-italic">
                    <IconVideo className="size-3" />
                  </i>
                ) : null}
              </span>
            ) : null}
          </span>
        )}
        {copied ? <span className="absolute inset-x-1 top-5 font-mono text-[9px] text-accent">{t("topbar.copied")}</span> : null}
      </button>
      <RowIconButton buttons={r.power} label={m.id} onClick={() => onRow(r.power.act, m)} icon="power" />
      <RowIconButton buttons={r.sleep} label={m.id} onClick={() => onRow(r.sleep.act, m)} icon="sleep" />
    </div>
  )
}

function RowIconButton({
  buttons,
  label,
  onClick,
  icon,
}: {
  buttons: { on: boolean; off: boolean; title: string }
  label: string
  onClick(): void
  icon: "power" | "sleep"
}) {
  const Glyph = icon === "power" ? IconPower : IconMoon
  return (
    <button
      type="button"
      onClick={onClick}
      disabled={buttons.off}
      title={buttons.title}
      aria-label={`${label}, ${buttons.title}`}
      className={cn(
        "grid size-6 shrink-0 place-items-center rounded-[6px] border transition-colors",
        buttons.on ? "border-warn/50 bg-warn/15 text-warn" : "border-border-line text-fg-2",
        buttons.off ? "opacity-45" : "hover:bg-surface-3 hover:text-fg",
      )}
    >
      <Glyph className="size-3.5" />
    </button>
  )
}