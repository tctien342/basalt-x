/**
 * The alias registry table (vanilla aliases.js drawTable + index.html
 * .al-table): name + display/about + the protection reason, the ordered
 * adapter stack as `id ×weight` chips (weighted ones accent), status + served
 * chips, the flags column (prefill ucen / looped / instructions / N skills —
 * each a word chip with a tooltip hint), and Edit/Delete disabled behind the
 * protection reason.
 */

import { Button } from "@/components/ui/button"
import { Chip } from "@/components/Chip"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { t } from "@/lib/strings"
import type { LoraAdapter } from "@/features/lora/domain"
import { weightText } from "@/features/lora/weights"

import { adapterLabel, protectedText, statusLabel, type AliasRow } from "./domain"

export interface AliasTableHandlers {
  edit(a: AliasRow): void
  remove(a: AliasRow): void
}

export function AliasTable({ rows, adapters, handlers }: { rows: AliasRow[]; adapters: Record<string, LoraAdapter>; handlers: AliasTableHandlers }) {
  return (
    <section aria-label={t("shell.tab.aliases")} className="glass-panel corner-bracket overflow-hidden">
      <div className="overflow-x-auto">
        <Table className="min-w-[680px] text-xs">
          <TableHeader>
            <TableRow className="border-border-line hover:bg-transparent">
              {[t("aliases.col.alias"), t("aliases.col.adapters"), t("aliases.col.status"), t("aliases.col.flags"), ""].map((h, i) => (
                <TableHead key={i} className="whitespace-nowrap px-3 py-2 text-[10px] uppercase tracking-[0.05em] text-fg-3">
                  {h}
                </TableHead>
              ))}
            </TableRow>
          </TableHeader>
          <TableBody>
            {rows.map((a) => {
              const sub = [a.display, a.about || a.purpose].filter(Boolean).join(" · ")
              const locked = !!a.protected
              const reason = protectedText(a)
              const skillCount = (a.skills ?? []).length
              return (
                <TableRow key={a.name} className="border-border-line/60 align-middle hover:bg-surface-2/60">
                  <TableCell className="px-3 py-2">
                    <div className="flex min-w-[160px] flex-col gap-0.5">
                      <b className="font-mono text-xs font-semibold text-fg">{a.name}</b>
                      {sub && <div className="max-w-[42ch] break-words text-[11px] leading-snug text-fg-3">{sub}</div>}
                      {a.protected && <div className="break-words font-mono text-[10px] leading-snug text-fg-3">{reason}</div>}
                    </div>
                  </TableCell>
                  <TableCell className="px-3 py-2">
                    <div className="flex max-w-[48ch] flex-wrap items-center gap-1">
                      {(a.adapters ?? []).length === 0 && <span className="font-mono text-[11px] text-fg-3">-</span>}
                      {(a.adapters ?? []).map((id) => {
                        const ad = adapters[id]
                        const w = a.weights?.[id]
                        const weighted = typeof w === "number" && Number.isFinite(w) && w !== 1
                        return (
                          <Chip
                            key={id}
                            tone={weighted ? "weight" : "plain"}
                            className="normal-case text-[11px] tracking-normal"
                            title={adapterLabel({ ...ad, id })}
                          >
                            {weighted ? `${id} ×${weightText(w)}` : id}
                          </Chip>
                        )
                      })}
                    </div>
                  </TableCell>
                  <TableCell className="px-3 py-2">
                    <div className="flex flex-wrap items-center gap-1">
                      <Chip tone={a.status === "live" ? "ok" : a.status === "testing" ? "warn" : "plain"} className="normal-case">
                        {statusLabel(a)}
                      </Chip>
                      {a.served && <Chip className="normal-case">{t("aliases.served")}</Chip>}
                    </div>
                  </TableCell>
                  <TableCell className="px-3 py-2">
                    <div className="flex flex-wrap items-center gap-1">
                      {a.prefill === "ucen" && <Chip className="normal-case">{t("aliases.prefillUcen")}</Chip>}
                      {a.looped && (
                        <Chip className="normal-case" title={t("aliases.loopedHint")}>
                          {t("aliases.looped")}
                        </Chip>
                      )}
                      {a.instructions && (
                        <Chip className="normal-case" title={t("aliases.instrMarkerHint")}>
                          {t("aliases.instrMarker")}
                        </Chip>
                      )}
                      {skillCount > 0 && (
                        <Chip className="normal-case" title={t("aliases.skillsMarkerHint")}>
                          {t("aliases.skillsMarker", { n: skillCount })}
                        </Chip>
                      )}
                      {a.prefill !== "ucen" && !a.looped && !a.instructions && skillCount === 0 && <span className="font-mono text-[11px] text-fg-3">-</span>}
                    </div>
                  </TableCell>
                  <TableCell className="px-3 py-2">
                    <div className="flex items-center gap-1.5 whitespace-nowrap">
                      <Button size="sm" variant="outline" disabled={locked} title={locked ? reason : undefined} onClick={() => handlers.edit(a)}>
                        {t("aliases.edit")}
                      </Button>
                      <Button size="sm" variant="outline" className="text-err" disabled={locked} title={locked ? reason : undefined} onClick={() => handlers.remove(a)}>
                        {t("aliases.delete")}
                      </Button>
                    </div>
                  </TableCell>
                </TableRow>
              )
            })}
          </TableBody>
        </Table>
      </div>
    </section>
  )
}
