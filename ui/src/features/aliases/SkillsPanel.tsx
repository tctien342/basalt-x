/**
 * The editor's Skills section (vanilla aliases.js: drawSkillChips,
 * drawSkillPicker, drawSkillChoices + addSkillSource): attached skills as
 * chips (name, id, SKILL.md size, Force load toggle, detach), a picker over
 * the unattached library, and add-from-skills.sh — a source (and optional
 * skill name) POSTs to /v1/skills; a multi-skill repo answers with choices
 * the panel renders (select-all + per-row checkboxes; duplicate names carry
 * their path) and "Add selected" re-posts with the pick.
 */

import { useState } from "react"

import { Button } from "@/components/ui/button"
import { Checkbox } from "@/components/ui/checkbox"
import { Input } from "@/components/ui/input"
import { formatSize } from "@/features/lora/domain"
import { t } from "@/lib/strings"

import { libMap, normalizeSkill, skillLabel, type DraftSkill, type SkillEntry } from "./domain"

export interface SkillChoice {
  name: string
  description?: string
  path?: string
}

export interface SkillsAddResult {
  choices?: SkillChoice[]
  truncated?: boolean
  total?: number
  added?: unknown[]
}

export interface SkillsPanelProps {
  skills: DraftSkill[]
  library: SkillEntry[]
  busy: boolean
  onForce(id: string, force: boolean): void
  onDetach(id: string): void
  onAttach(id: string): void
  /** POST /v1/skills; null on failure (the panel already noticed). */
  addFromSource(input: { source: string; skill?: string; pick?: string[] }): Promise<SkillsAddResult | null>
  onNotice(text: string, bad?: boolean): void
}

export function SkillsPanel({ skills, library, busy, onForce, onDetach, onAttach, addFromSource, onNotice }: SkillsPanelProps) {
  const [sourceText, setSourceText] = useState("")
  const [skillName, setSkillName] = useState("")
  const [pick, setPick] = useState("")
  const [choices, setChoices] = useState<SkillChoice[] | null>(null)
  const [choicesSource, setChoicesSource] = useState<{ source: string; skill: string } | null>(null)

  const map = libMap(library)
  const attached = (skills ?? []).map(normalizeSkill).filter((x): x is { id: string; force: boolean } => !!x)
  const attachedIds = new Set(attached.map((x) => x.id))
  const pickable = (library ?? []).filter((e) => e && e.id && !attachedIds.has(e.id))

  const submitSource = async (pick?: string[]) => {
    const src = sourceText.trim()
    if (!src && pick === undefined) {
      onNotice(t("aliases.skillSourceNeeded"), true)
      return
    }
    if (busy) return
    const result = await addFromSource({ source: src, skill: skillName.trim() || undefined, pick })
    if (!result) return
    if (result.choices?.length) {
      setChoices(result.choices)
      setChoicesSource({ source: src, skill: skillName.trim() })
      onNotice(
        result.truncated
          ? t("aliases.skillChoicesTruncated", { n: result.choices.length, total: result.total ?? result.choices.length })
          : t("aliases.skillChoicesMsg", { n: result.choices.length }),
      )
      return
    }
    setChoices(null)
    setChoicesSource(null)
    setSourceText("")
    setSkillName("")
    const added = (result.added ?? []).length
    onNotice(t("aliases.skillAdded", { n: added }))
  }

  return (
    <div className="grid gap-2.5">
      <div className="flex items-baseline gap-2">
        <b className="text-xs font-semibold text-fg">{t("aliases.skills")}</b>
        <span className="text-[10px] leading-snug text-fg-3">{t("aliases.skillsHint")}</span>
      </div>

      {attached.length === 0 ? (
        <p className="font-mono text-[11px] text-fg-3">{t("aliases.skillsEmpty")}</p>
      ) : (
        <div className="grid gap-1">
          {attached.map((sk) => {
            const e = map[sk.id]
            return (
              <div key={sk.id} data-id={sk.id} className="flex items-center gap-2 rounded-md border border-border-line bg-surface-2 px-2 py-1.5">
                <div className="flex min-w-0 flex-col">
                  <b className="truncate text-[11px] font-semibold text-fg">{skillLabel(e, sk.id)}</b>
                  <span className="truncate font-mono text-[10px] text-fg-3">{sk.id}</span>
                </div>
                <span className="tnum ml-auto shrink-0 font-mono text-[10px] text-fg-3" title={t("aliases.skillSizeHint")}>
                  {e?.skill_md_bytes != null ? formatSize(e.skill_md_bytes) : "-"}
                </span>
                <label className="flex shrink-0 cursor-pointer items-center gap-1.5" title={t("aliases.skillForceHint")}>
                  <Checkbox checked={sk.force} disabled={busy} onCheckedChange={(checked) => onForce(sk.id, checked === true)} />
                  <span className="text-[11px] text-fg-2">{t("aliases.skillForce")}</span>
                </label>
                <Button
                  variant="ghost"
                  size="icon-xs"
                  className="shrink-0 text-err"
                  disabled={busy}
                  aria-label={t("aliases.skillDetach", { name: skillLabel(e, sk.id) })}
                  onClick={() => onDetach(sk.id)}
                >
                  ×
                </Button>
              </div>
            )
          })}
        </div>
      )}

      <div className="flex items-center gap-2">
        <select
          aria-label={t("aliases.attachSkill")}
          className="h-8 min-w-0 flex-1 rounded-md border border-border-line bg-surface-2 px-2 text-[11px] text-fg disabled:opacity-50"
          disabled={busy || pickable.length === 0}
          value={pick}
          onChange={(event) => setPick(event.target.value)}
        >
          <option value="">…</option>
          {pickable.map((e) => (
            <option key={e.id} value={e.id}>
              {`${e.name || e.id}${e.description ? " · " + String(e.description).slice(0, 72) : ""}`}
            </option>
          ))}
        </select>
        <Button
          variant="outline"
          size="sm"
          disabled={busy || !pick || pickable.length === 0}
          onClick={() => {
            onAttach(pick)
            setPick("")
          }}
        >
          {t("aliases.attachSkill")}
        </Button>
      </div>

      <div className="flex items-center gap-2">
        <Input
          aria-label={t("aliases.addFromSkills")}
          placeholder={t("aliases.skillSourcePh")}
          autoComplete="off"
          value={sourceText}
          onChange={(event) => setSourceText(event.target.value)}
          className="h-8 flex-1 text-[11px]"
        />
        <Input
          aria-label={t("aliases.skillNamePh")}
          placeholder={t("aliases.skillNamePh")}
          autoComplete="off"
          value={skillName}
          onChange={(event) => setSkillName(event.target.value)}
          className="h-8 w-40 text-[11px]"
        />
        <Button variant="outline" size="sm" disabled={busy} onClick={() => void submitSource()}>
          {t("aliases.addFromSkills")}
        </Button>
      </div>

      {choices && choices.length > 0 && (
        <SkillChoices
          key={`${choicesSource?.source ?? ""}|${choicesSource?.skill ?? ""}|${choices.length}`}
          choices={choices}
          busy={busy}
          onAdd={(names) => void submitSource(names)}
        />
      )}
    </div>
  )
}

/** The choice list of a multi-skill repo add (vanilla drawSkillChoices). */
function SkillChoices({ choices, busy, onAdd }: { choices: SkillChoice[]; busy: boolean; onAdd(names: string[]): void }) {
  const [checked, setChecked] = useState<boolean[]>(() => choices.map(() => true))
  const all = checked.every(Boolean)

  const add = () => {
    const counts: Record<string, number> = {}
    for (const c of choices) counts[c.name] = (counts[c.name] || 0) + 1
    const names = choices.filter((_, i) => checked[i]).map((c) => (counts[c.name] > 1 && c.path ? c.path : c.name))
    if (names.length) onAdd(names)
  }

  return (
    <div className="grid gap-1.5 rounded-md border border-border-line bg-surface-2 p-2">
      <div className="flex items-center gap-2">
        <b className="text-[11px] font-semibold text-fg">{t("aliases.skillChoices")}</b>
        <label className="ml-auto flex cursor-pointer items-center gap-1.5">
          <Checkbox
            checked={all}
            disabled={busy}
            onCheckedChange={(v) => setChecked(choices.map(() => v === true))}
          />
          <span className="text-[11px] text-fg-2">{t("aliases.skillSelectAll")}</span>
        </label>
        <Button variant="default" size="sm" disabled={busy} onClick={add}>
          {t("aliases.addSelected")}
        </Button>
      </div>
      {choices.map((c, i) => (
        <label key={`${c.name}-${i}`} className="flex cursor-pointer items-baseline gap-2 px-1 py-0.5">
          <Checkbox checked={!!checked[i]} disabled={busy} onCheckedChange={(v) => setChecked((prev) => prev.map((x, k) => (k === i ? v === true : x)))} />
          <b className="text-[11px] font-semibold text-fg">{c.name}</b>
          <span className="font-mono text-[10px] text-fg-3">{c.path || "."}</span>
          <span className="truncate text-[10px] text-fg-3">{c.description || ""}</span>
        </label>
      ))}
    </div>
  )
}
