/**
 * The skills library card (vanilla aliases.js drawSkillLibrary +
 * index.html #al-skill-lib): entries grouped by pack ("owner/repo"), each
 * row with its meta line (files · bytes · SKILL.md size · sub-skills · the
 * pinned commit), its update state (update available / up to date / not
 * checked / check failed — tooltip carries the pinned commit or the error),
 * the aliases using it, Update / Update pack / Remove. A skill an alias uses
 * cannot be removed (the rule is the disabled button + the used-by tooltip).
 */

import { Button } from "@/components/ui/button"
import { Chip } from "@/components/Chip"
import { t } from "@/lib/strings"
import { cn } from "cn"

import { packGroups, skillCommitShort, skillMeta, updateText, type SkillEntry } from "./domain"

export interface SkillsLibraryProps {
  library: SkillEntry[]
  busy: boolean
  onUpdate(id: string): void
  onUpdatePack(id: string): void
  onRemove(entry: SkillEntry): void
}

export function SkillsLibrary({ library, busy, onUpdate, onUpdatePack, onRemove }: SkillsLibraryProps) {
  const groups = packGroups(library)
  if (groups.length === 0) return null

  return (
    <section aria-label={t("aliases.skillLibrary")} className="glass-panel corner-bracket overflow-hidden">
      <div className="flex items-baseline gap-2 border-b border-border-line/60 px-4 py-2.5">
        <b className="text-sm font-medium text-fg">{t("aliases.skillLibrary")}</b>
        <span className="tnum font-mono text-[10px] text-fg-3">{library.length}</span>
      </div>
      <div className="divide-y divide-border-line/40">
        {groups.map((g) => {
          const anyUp = g.rows.find((e) => e.update?.available)
          const showHeader = g.pack && (g.rows.length > 1 || anyUp)
          return (
            <div key={g.pack || "__"} className="contents">
              {showHeader && (
                <div className="flex items-center gap-2 bg-surface-2/60 px-4 py-1.5">
                  <b className="font-mono text-[11px] font-semibold text-fg-2">{g.pack}</b>
                  <span className="tnum font-mono text-[10px] text-fg-3">{t("aliases.packCount", { n: g.rows.length })}</span>
                  {anyUp && (
                    <Button variant="ghost" size="sm" className="ml-auto" disabled={busy} onClick={() => onUpdatePack(anyUp.id)}>
                      {t("aliases.updatePack")}
                    </Button>
                  )}
                </div>
              )}
              {g.rows.map((e) => {
                const users = e.users ?? []
                const up = e.update?.available === true
                return (
                  <div key={e.id} data-id={e.id} className="flex flex-wrap items-center gap-x-3 gap-y-1 px-4 py-2">
                    <div className="flex min-w-0 flex-1 flex-col gap-0.5">
                      <div className="flex items-baseline gap-2">
                        <b className="truncate text-[11px] font-semibold text-fg">{e.name || e.id}</b>
                        <span className="truncate font-mono text-[10px] text-fg-3">{e.id}</span>
                      </div>
                      {e.description && <div className="max-w-[60ch] truncate text-[11px] text-fg-3">{e.description}</div>}
                      <span className="tnum font-mono text-[10px] text-fg-3">{skillMeta(e)}</span>
                    </div>
                    <div className="flex shrink-0 items-center gap-2">
                      <Chip
                        tone={up ? "warn" : e.update?.error ? "err" : "plain"}
                        className="normal-case"
                        title={e.update?.error || t("aliases.skillCommit", { commit: skillCommitShort(e) })}
                      >
                        {updateText(e)}
                      </Chip>
                      {users.length > 0 && <span className="font-mono text-[10px] text-fg-3">{t("aliases.skillUsedBy", { names: users.join(", ") })}</span>}
                    </div>
                    <div className={cn("flex shrink-0 items-center gap-1.5")}>
                      {up && (
                        <Button variant="outline" size="sm" disabled={busy} onClick={() => onUpdate(e.id)}>
                          {t("aliases.update")}
                        </Button>
                      )}
                      <Button
                        variant="outline"
                        size="sm"
                        className="text-err"
                        disabled={busy || users.length > 0}
                        title={users.length > 0 ? t("aliases.skillUsedBy", { names: users.join(", ") }) : undefined}
                        onClick={() => onRemove(e)}
                      >
                        {t("aliases.remove")}
                      </Button>
                    </div>
                  </div>
                )
              })}
            </div>
          )
        })}
      </div>
    </section>
  )
}
