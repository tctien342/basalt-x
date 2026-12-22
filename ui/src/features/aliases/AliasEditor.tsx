/**
 * The alias editor — the FormSheet carrying the vanilla #al-editor (plan
 * Task 6 step 2): name/display/status/looped, the ordered adapter stack with
 * per-adapter WeightControl + move/remove + the add-adapter picker,
 * purpose/about, the instructions textarea (8000 cap + live counter), the
 * Skills section, and the validation messages.
 *
 * Validate-first: every draft change schedules POST …/aliases/validate
 * (the vanilla delays: 250 ms field input, 150 ms change/skills, 200 ms stack
 * ops, 300 ms weights, 0 ms on open) behind a sequence number, so a late
 * response for a superseded draft never overwrites newer messages. Saving
 * posts create/update; the parent keeps the sheet open on failure.
 */

import { useEffect, useRef, useState } from "react"

import { api } from "@/api/client"
import { Button } from "@/components/ui/button"
import { Checkbox } from "@/components/ui/checkbox"
import { FormSheet } from "@/components/FormSheet"
import { Input } from "@/components/ui/input"
import { Label } from "@/components/ui/label"
import { Textarea } from "@/components/ui/textarea"
import { formatSize, type LoraAdapter } from "@/features/lora/domain"
import { WeightControl } from "@/features/lora/WeightControl"
import { defaultWeight, weightText } from "@/features/lora/weights"
import { t } from "@/lib/strings"
import { cn } from "cn"

import {
  adapterLabel,
  draftBody,
  instrCount,
  maxPacked,
  rankText,
  targetsText,
  MAX_INSTR,
  type AliasDraft,
  type AliasDraftBody,
  type AliasValidation,
  type SkillEntry,
} from "./domain"
import { SkillsPanel, type SkillsAddResult } from "./SkillsPanel"

export interface AliasEditorProps {
  draft: AliasDraft
  adapters: Record<string, LoraAdapter>
  library: SkillEntry[]
  skillsBusy: boolean
  onChange(draft: AliasDraft): void
  onClose(): void
  /** Create/update; resolves { ok: false } (with the notice set) when the server refused. */
  onSave(body: AliasDraftBody, editingName: string | null): Promise<{ ok: boolean; error?: string }>
  /** POST /v1/skills for the add-from-source flow (the page owns the library refresh). */
  addSkillSource(input: { source: string; skill?: string; pick?: string[] }): Promise<SkillsAddResult | null>
  onNotice(text: string, bad?: boolean): void
}

export function AliasEditor({ draft, adapters, library, skillsBusy, onChange, onClose, onSave, addSkillSource, onNotice }: AliasEditorProps) {
  const [val, setVal] = useState<AliasValidation | null>(null)
  const [saving, setSaving] = useState(false)
  const [pickerId, setPickerId] = useState("")
  const valTimer = useRef<ReturnType<typeof setTimeout> | null>(null)
  const valSeq = useRef(0)
  const draftRef = useRef(draft)
  draftRef.current = draft

  const editing = draft.editingName

  /** Schedule a validation POST after `ms`; the seq guard drops stale answers. */
  function scheduleValidate(ms: number) {
    if (valTimer.current) clearTimeout(valTimer.current)
    valTimer.current = setTimeout(() => void validateNow(), ms)
  }

  async function validateNow() {
    const d = draftRef.current
    const seq = ++valSeq.current
    const body: AliasDraftBody & { creating: boolean } = { ...draftBody(d), creating: !d.editingName }
    try {
      const result = await api.lora.validate(body)
      if (seq !== valSeq.current) return
      setVal(result)
    } catch (error) {
      if (seq !== valSeq.current) return
      setVal({ ok: false, errors: [error instanceof Error ? error.message : String(error)], warnings: [] })
    }
  }

  // Validate on open (vanilla openNew/openEdit → scheduleValidate(0)).
  useEffect(() => {
    scheduleValidate(0)
    return () => {
      if (valTimer.current) clearTimeout(valTimer.current)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  function patch(next: Partial<AliasDraft>, ms = 250) {
    onChange({ ...draftRef.current, ...next })
    scheduleValidate(ms)
  }

  /* ---- adapter stack ---- */

  const stackOptions = Object.values(adapters).filter((a) => a && !draft.adapters.includes(a.id))

  function addAdapter() {
    const id = pickerId
    if (!id || draft.adapters.includes(id)) return
    const weights = { ...draft.weights }
    if (defaultWeight(id) !== 1) weights[id] = defaultWeight(id)
    else delete weights[id]
    setPickerId("")
    patch({ adapters: [...draft.adapters, id], weights }, 200)
  }

  function moveAdapter(i: number, d: number) {
    const j = i + d
    if (j < 0 || j >= draft.adapters.length) return
    const next = draft.adapters.slice()
    ;[next[i], next[j]] = [next[j], next[i]]
    patch({ adapters: next }, 200)
  }

  function removeAdapter(i: number) {
    const next = draft.adapters.slice()
    const [id] = next.splice(i, 1)
    const weights = { ...draft.weights }
    delete weights[id] // a removed adapter loses its weight ({} clear)
    patch({ adapters: next, weights }, 200)
  }

  function setWeight(id: string, w: number) {
    const weights = { ...draft.weights }
    if (w === 1) delete weights[id]
    else weights[id] = w
    patch({ weights }, 300)
  }

  /* ---- skills ---- */

  function setSkillForce(id: string, force: boolean) {
    onChange({
      ...draft,
      skills: draft.skills.map((x) => (typeof x === "string" ? (x === id ? { id, force } : x) : x.id === id ? { id, force } : x)),
    })
    scheduleValidate(150)
  }

  function removeSkill(id: string) {
    onChange({ ...draft, skills: draft.skills.filter((x) => (typeof x === "string" ? x !== id : x.id !== id)) })
    scheduleValidate(150)
  }

  /* ---- save ---- */

  async function save() {
    setSaving(true)
    try {
      const result = await onSave(draftBody(draft), editing)
      if (!result.ok) setVal({ ok: false, errors: result.error ? [result.error] : val?.errors ?? [], warnings: [] })
    } finally {
      setSaving(false)
    }
  }

  /* ---- render ---- */

  const p = val?.ok ? maxPacked(val.packed_rank) : null
  const instrLen = instrCount(draft.instructions)

  return (
    <FormSheet
      open
      onOpenChange={(open) => {
        if (!open) onClose()
      }}
      title={editing ? t("aliases.editTitle", { name: editing }) : t("aliases.newTitle")}
      footer={
        <div className="flex w-full items-center justify-end gap-2">
          <Button variant="outline" onClick={onClose} disabled={saving}>
            {t("confirm.cancel")}
          </Button>
          <Button variant="default" disabled={saving} onClick={() => void save()}>
            {editing ? t("aliases.save") : t("aliases.create")}
          </Button>
        </div>
      }
    >
      <div className="grid gap-4 py-2">
        <div className="grid gap-3 sm:grid-cols-2">
          <div className="grid gap-1.5">
            <Label htmlFor="al-f-name">{t("aliases.f.name")}</Label>
            <Input
              id="al-f-name"
              value={draft.name}
              readOnly={!!editing}
              pattern="[A-Za-z0-9._-]+"
              placeholder={t("aliases.f.namePh")}
              autoComplete="off"
              onChange={(e) => patch({ name: e.target.value })}
            />
          </div>
          <div className="grid gap-1.5">
            <Label htmlFor="al-f-display">{t("aliases.f.display")}</Label>
            <Input id="al-f-display" value={draft.display} autoComplete="off" onChange={(e) => patch({ display: e.target.value })} />
          </div>
          <div className="grid gap-1.5">
            <Label htmlFor="al-f-status">{t("aliases.f.status")}</Label>
            <select
              id="al-f-status"
              className="h-8 rounded-md border border-border-line bg-surface-2 px-2 text-xs text-fg"
              value={draft.status}
              onChange={(e) => {
                const status = e.target.value === "testing" ? "testing" : "live"
                // a testing alias never carries :looped (vanilla forces it off)
                patch(status === "live" ? { status } : { status, looped: false }, 150)
              }}
            >
              <option value="live">{t("aliases.f.statusLive")}</option>
              <option value="testing">{t("aliases.f.statusTesting")}</option>
            </select>
          </div>
          <label className={cn("flex items-center gap-2 self-end pb-1.5", draft.status !== "live" && "opacity-50")}>
            <Checkbox
              id="al-f-looped"
              checked={draft.looped}
              disabled={draft.status !== "live"}
              onCheckedChange={(v) => patch({ looped: v === true }, 150)}
            />
            <span className="text-xs text-fg-2">{t("aliases.f.looped")}</span>
          </label>
        </div>

        <div className="grid gap-2">
          <div className="flex items-baseline gap-2">
            <b className="text-xs font-semibold text-fg">{t("aliases.stack")}</b>
            <span className="text-[10px] leading-snug text-fg-3">{t("aliases.stackHint")}</span>
          </div>
          {draft.adapters.length === 0 ? (
            <p className="font-mono text-[11px] text-fg-3">{t("aliases.stackEmpty")}</p>
          ) : (
            <div className="grid gap-1">
              {draft.adapters.map((id, i) => {
                const a = adapters[id]
                const w = draft.weights[id]
                const weight = typeof w === "number" && Number.isFinite(w) ? w : 1
                return (
                  <div
                    key={id}
                    data-id={id}
                    data-weight={weightText(weight)}
                    className={cn(
                      "flex flex-wrap items-center gap-2 rounded-md border bg-surface-2 px-2 py-1.5",
                      weight !== 1 ? "border-accent/40" : "border-border-line",
                    )}
                  >
                    <span className="tnum w-4 shrink-0 text-center font-mono text-[10px] text-fg-3">{i + 1}</span>
                    <div className="flex min-w-0 flex-col">
                      <div className="flex items-baseline gap-1.5">
                        <b className="truncate font-mono text-[11px] font-semibold text-fg">{id}</b>
                        <span className="truncate font-mono text-[10px] text-fg-3">{targetsText(a)}</span>
                      </div>
                      <span className="tnum font-mono text-[10px] text-fg-3">
                        {rankText(a)} · {formatSize(a?.engine_bytes ?? a?.engine?.table_bytes)}
                      </span>
                    </div>
                    <span className="ml-auto">
                      <WeightControl adapterId={id} weight={weight} onChange={(cw) => setWeight(id, cw)} />
                    </span>
                    <span className="flex shrink-0 items-center gap-0.5">
                      <Button variant="ghost" size="icon-xs" disabled={i === 0} aria-label={t("aliases.moveUp", { id })} onClick={() => moveAdapter(i, -1)}>
                        ↑
                      </Button>
                      <Button
                        variant="ghost"
                        size="icon-xs"
                        disabled={i === draft.adapters.length - 1}
                        aria-label={t("aliases.moveDown", { id })}
                        onClick={() => moveAdapter(i, 1)}
                      >
                        ↓
                      </Button>
                      <Button variant="ghost" size="icon-xs" className="text-err" aria-label={t("aliases.removeStack", { id })} onClick={() => removeAdapter(i)}>
                        ×
                      </Button>
                    </span>
                  </div>
                )
              })}
            </div>
          )}
          <div className="flex items-center gap-2">
            <select
              aria-label={t("aliases.addAdapter")}
              className="h-8 min-w-0 flex-1 rounded-md border border-border-line bg-surface-2 px-2 text-[11px] text-fg disabled:opacity-50"
              disabled={stackOptions.length === 0}
              value={pickerId}
              onChange={(e) => setPickerId(e.target.value)}
            >
              <option value="">…</option>
              {stackOptions.map((a) => (
                <option key={a.id} value={a.id}>
                  {adapterLabel(a)}
                </option>
              ))}
            </select>
            <Button variant="outline" size="sm" disabled={!pickerId || stackOptions.length === 0} onClick={addAdapter}>
              {t("aliases.addAdapter")}
            </Button>
          </div>
        </div>

        <div className="grid gap-3 sm:grid-cols-2">
          <div className="grid gap-1.5">
            <Label htmlFor="al-f-purpose">{t("aliases.f.purpose")}</Label>
            <Input id="al-f-purpose" value={draft.purpose} autoComplete="off" onChange={(e) => patch({ purpose: e.target.value })} />
          </div>
          <div className="grid gap-1.5">
            <Label htmlFor="al-f-about">{t("aliases.f.about")}</Label>
            <Input id="al-f-about" value={draft.about} autoComplete="off" onChange={(e) => patch({ about: e.target.value })} />
          </div>
        </div>

        <div className="grid gap-1.5">
          <div className="flex items-baseline justify-between gap-2">
            <Label htmlFor="al-f-instructions">{t("aliases.instr")}</Label>
            <span className="tnum font-mono text-[10px] text-fg-3">{t("aliases.instrCount", { n: instrLen, cap: MAX_INSTR })}</span>
          </div>
          <Textarea
            id="al-f-instructions"
            rows={4}
            maxLength={MAX_INSTR}
            placeholder={t("aliases.instrPh")}
            value={draft.instructions}
            onChange={(e) => patch({ instructions: e.target.value })}
          />
        </div>

        <SkillsPanel
          skills={draft.skills}
          library={library}
          busy={skillsBusy}
          onForce={setSkillForce}
          onDetach={removeSkill}
          onAttach={(id) => {
            if (!draft.skills.some((x) => (typeof x === "string" ? x === id : x.id === id))) patch({ skills: [...draft.skills, { id, force: false }] }, 150)
          }}
          addFromSource={addSkillSource}
          onNotice={onNotice}
        />

        <div role="status" className="grid gap-1">
          {(val?.errors ?? []).map((e, i) => (
            <div key={`e${i}`} className="break-words font-mono text-[11px] text-err">
              {e}
            </div>
          ))}
          {(val?.warnings ?? []).map((w, i) => (
            <div key={`w${i}`} className="break-words font-mono text-[11px] text-warn">
              {w}
            </div>
          ))}
          {val?.ok && (
            <div className="break-words font-mono text-[11px] text-ok">
              {t("aliases.valid", { rank: p ? t("aliases.rankOk", { mod: p[0], n: p[1], cap: val.r_cap ?? "" }) : t("aliases.rankNone") })}
            </div>
          )}
        </div>
      </div>
    </FormSheet>
  )
}
