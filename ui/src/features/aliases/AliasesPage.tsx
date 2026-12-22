/**
 * The Aliases tab (plan Task 6 steps 2–3, port of serve/web/aliases.js + the
 * legacy #view-aliases markup): the registry table, the editor FormSheet
 * (validate-first), the skills library card, the test card, and the two
 * ConfirmDialogs (delete alias, remove skill).
 *
 * Polling: three feeds on the 10 s aliases cadence (load-on-show) — the
 * registry ("aliases"), the adapter library ("lora", the shared resource the
 * LoRA tab polls at 5 s/1 s) and the skills library ("skills"). Mutations
 * refresh the feeds they touch; nothing invents its own interval.
 */

import { useEffect, useMemo, useState } from "react"

import { ApiError, api } from "@/api/client"
import { ConfirmDialog } from "@/components/ConfirmDialog"
import { Button } from "@/components/ui/button"
import type { LoraAdapter } from "@/features/lora/domain"
import { usePoll } from "@/lib/usePoll"
import { t } from "@/lib/strings"

import { AliasEditor } from "./AliasEditor"
import { AliasTable } from "./AliasTable"
import {
  baseAlias,
  limitsText,
  normalizeSkill,
  type AliasDraft,
  type AliasDraftBody,
  type AliasRow,
  type AliasesData,
  type SkillEntry,
} from "./domain"
import type { SkillsAddResult } from "./SkillsPanel"
import { SkillsLibrary } from "./SkillsLibrary"
import { TestCard } from "./TestCard"

interface Notice {
  text: string
  bad: boolean
}

function messageOf(error: unknown): string {
  if (error instanceof ApiError) return error.message
  return error instanceof Error ? error.message : String(error)
}

function newDraft(): AliasDraft {
  return { name: "", adapters: [], weights: {}, display: "", purpose: "", about: "", instructions: "", skills: [], status: "live", looped: false, editingName: null }
}

function editDraft(a: AliasRow): AliasDraft {
  return {
    name: a.name,
    adapters: (a.adapters ?? []).slice(),
    weights: { ...(a.weights ?? {}) },
    display: a.display ?? "",
    purpose: a.purpose ?? "",
    about: a.about ?? "",
    instructions: a.instructions ?? "",
    skills: (a.skills ?? []).map(normalizeSkill).filter((x): x is { id: string; force: boolean } => !!x),
    status: a.status === "testing" ? "testing" : "live",
    looped: !!a.looped,
    editingName: a.name,
  }
}

export default function AliasesPage() {
  const aliasesPoll = usePoll("aliases", api.lora.aliases, { intervalMs: 10_000 })
  const loraPoll = usePoll("lora", api.lora.list, { intervalMs: 10_000 })
  const skillsPoll = usePoll("skills", api.skills.list, { intervalMs: 10_000 })

  const [notice, setNotice] = useState<Notice | null>(null)
  const [editing, setEditing] = useState<AliasDraft | null>(null)
  const [deleteTarget, setDeleteTarget] = useState<AliasRow | null>(null)
  const [skillRemoveTarget, setSkillRemoveTarget] = useState<SkillEntry | null>(null)
  const [skillsBusy, setSkillsBusy] = useState(false)

  const data = aliasesPoll.data as AliasesData | undefined
  const rows = useMemo<AliasRow[]>(() => (data?.aliases ?? []) as AliasRow[], [data])
  const adapters = useMemo<Record<string, LoraAdapter>>(
    () => Object.fromEntries((loraPoll.data?.adapters ?? []).map((a) => [a.id, a as LoraAdapter])),
    [loraPoll.data],
  )
  const library = (skillsPoll.data?.skills ?? []) as SkillEntry[]
  const base = baseAlias(rows, data?.base)
  const servedCount = rows.filter((a) => a.served).length

  // The registry's error is the page's status line (vanilla load(): the lora
  // and skills reads fail silently).
  useEffect(() => {
    if (!aliasesPoll.error) return
    setNotice({
      text: aliasesPoll.error instanceof ApiError && aliasesPoll.error.status === 404 ? t("aliases.none") : messageOf(aliasesPoll.error),
      bad: true,
    })
  }, [aliasesPoll.error])

  function refreshAll() {
    aliasesPoll.refresh()
    loraPoll.refresh()
    skillsPoll.refresh()
  }

  function refreshLibrary() {
    skillsPoll.refresh()
  }

  /* ---- editor ---- */

  async function saveAlias(body: AliasDraftBody, editingName: string | null): Promise<{ ok: boolean; error?: string }> {
    try {
      if (editingName) await api.lora.updateAlias(editingName, body)
      else await api.lora.createAlias(body)
      setNotice({ text: editingName ? t("aliases.savedEdit", { name: editingName }) : t("aliases.savedNew", { name: body.name }), bad: false })
      setEditing(null)
      refreshAll()
      return { ok: true }
    } catch (error) {
      const message = messageOf(error)
      setNotice({ text: error instanceof ApiError && error.status === 409 ? message : t("aliases.saveFailed", { why: message }), bad: true })
      return { ok: false, error: message }
    }
  }

  async function addSkillSource(input: { source: string; skill?: string; pick?: string[] }): Promise<SkillsAddResult | null> {
    try {
      const result = (await api.skills.add(input)) as SkillsAddResult
      if (!result.choices?.length) refreshLibrary()
      return result
    } catch (error) {
      setNotice({ text: t("aliases.skillAddFailed", { why: messageOf(error) }), bad: true })
      return null
    }
  }

  /* ---- delete ---- */

  async function doDelete(a: AliasRow) {
    try {
      await api.lora.deleteAlias(a.name)
      setNotice({ text: t("aliases.deleted", { name: a.name }), bad: false })
      refreshAll()
    } catch (error) {
      setNotice({ text: t("aliases.deleteFailed", { why: messageOf(error) }), bad: true })
    }
  }

  /* ---- skills library ---- */

  async function updateSkill(id: string, pack: boolean) {
    if (skillsBusy) return
    setSkillsBusy(true)
    try {
      await api.skills.update(id, pack ? { pack: true } : {})
      setNotice({ text: t("aliases.skillUpdated", { id }), bad: false })
      refreshLibrary()
    } catch (error) {
      setNotice({ text: t("aliases.skillUpdateFailed", { why: messageOf(error) }), bad: true })
    } finally {
      setSkillsBusy(false)
    }
  }

  async function doRemoveSkill(e: SkillEntry) {
    try {
      await api.skills.remove(e.id)
      setNotice({ text: t("aliases.skillRemoved", { id: e.id }), bad: false })
      setEditing((prev) => (prev ? { ...prev, skills: prev.skills.filter((x) => (typeof x === "string" ? x !== e.id : x.id !== e.id)) } : prev))
      refreshLibrary()
    } catch (error) {
      setNotice({ text: t("aliases.skillRemoveFailed", { why: messageOf(error) }), bad: true })
    }
  }

  return (
    <section aria-label={t("shell.tab.aliases")} className="flex flex-col gap-3">
      <div className="flex flex-wrap items-center gap-3">
        <span className="text-sm font-semibold tracking-[-0.01em] text-fg">{t("aliases.title")}</span>
        <span className="tnum inline-flex h-[22px] items-center rounded border border-border-line px-2 font-mono text-[11px] text-fg-2">
          {servedCount} / {rows.length}
        </span>
        <span role="status" aria-live="polite" className={notice?.bad ? "min-w-0 break-words font-mono text-[11px] text-err" : "min-w-0 break-words font-mono text-[11px] text-fg-3"}>
          {notice?.text ?? ""}
        </span>
        <span className="grow" />
        {(() => {
          const limits = limitsText(data?.r_cap, data?.arena)
          return limits ? <span className="tnum font-mono text-[10px] text-fg-3">{limits}</span> : null
        })()}
        <Button
          variant="outline"
          size="sm"
          onClick={() => {
            setNotice(null)
            refreshAll()
          }}
        >
          {t("aliases.refresh")}
        </Button>
        <Button variant="default" size="sm" onClick={() => setEditing(newDraft())}>
          {t("aliases.new")}
        </Button>
      </div>

      {editing && (
        <AliasEditor
          draft={editing}
          adapters={adapters}
          library={library}
          skillsBusy={skillsBusy}
          onChange={setEditing}
          onClose={() => setEditing(null)}
          onSave={saveAlias}
          addSkillSource={addSkillSource}
          onNotice={(text, bad) => setNotice({ text, bad: bad ?? false })}
        />
      )}

      <SkillsLibrary
        library={library}
        busy={skillsBusy}
        onUpdate={(id) => void updateSkill(id, false)}
        onUpdatePack={(id) => void updateSkill(id, true)}
        onRemove={setSkillRemoveTarget}
      />

      <div className="grid gap-3">
        {rows.length > 0 ? (
          <AliasTable rows={rows} adapters={adapters} handlers={{ edit: (a) => setEditing(editDraft(a)), remove: setDeleteTarget }} />
        ) : (
          <section className="glass-panel corner-bracket p-4 font-mono text-xs text-fg-3">{t("aliases.empty")}</section>
        )}
        <TestCard rows={rows} base={base} />
      </div>

      <ConfirmDialog
        open={deleteTarget != null}
        onOpenChange={(open) => {
          if (!open) setDeleteTarget(null)
        }}
        title={deleteTarget ? t("aliases.delete") : ""}
        description={deleteTarget ? t("aliases.confirmDelete", { name: deleteTarget.name }) : undefined}
        confirmLabel={t("aliases.delete")}
        destructive
        onConfirm={() => {
          if (deleteTarget) void doDelete(deleteTarget)
        }}
      />

      <ConfirmDialog
        open={skillRemoveTarget != null}
        onOpenChange={(open) => {
          if (!open) setSkillRemoveTarget(null)
        }}
        title={skillRemoveTarget ? t("aliases.remove") : ""}
        description={skillRemoveTarget ? t("aliases.confirmRemoveSkill", { name: skillRemoveTarget.name || skillRemoveTarget.id }) : undefined}
        confirmLabel={t("aliases.remove")}
        destructive
        onConfirm={() => {
          if (skillRemoveTarget) void doRemoveSkill(skillRemoveTarget)
        }}
      />
    </section>
  )
}
