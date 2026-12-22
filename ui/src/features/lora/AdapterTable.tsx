/**
 * The adapter library table (vanilla lora.js drawTable + index.html
 * #view-lora): dense rows, sticky-free overflow-x card, every data field as
 * text. Rich metadata (full revision, rank, targets, engine detail, last
 * used) expands INLINE UNDER ITS ROW via InfoPopover (DESIGN.md §7) — it
 * never covers neighbouring values.
 */

import { Button } from "@/components/ui/button"
import { Chip } from "@/components/Chip"
import { InfoPopover } from "@/components/InfoPopover"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { t } from "@/lib/strings"

import {
  agoText,
  canLoad,
  canUnload,
  canUpdate,
  engineChip,
  formatSize,
  shortRev,
  statusLevel,
  whereText,
  type LoraAdapter,
} from "./domain"

export interface AdapterTableHandlers {
  onUpdate(a: LoraAdapter): void
  onLoad(a: LoraAdapter): void
  onUnload(a: LoraAdapter): void
}

/** The pinned-detail lines under a row: revision, ranks, VRAM, last used. */
function detailLines(a: LoraAdapter): [string, string][] {
  const lines: [string, string][] = []
  if (a.revision) lines.push(["revision", a.revision])
  if (a.rank != null) lines.push(["rank", `r${a.rank}`])
  if (a.targets) lines.push(["targets", a.targets])
  if (a.license) lines.push(["license", a.license])
  if (a.kind) lines.push(["kind", a.kind])
  if (a.source?.repo) lines.push([t("lora.detail.source"), whereText(a)])
  const eng = a.engine
  if (eng) {
    const state = [
      eng.state ?? "",
      eng.vram_bytes != null ? formatSize(eng.vram_bytes) : "",
      eng.table_bytes != null ? `table ${formatSize(eng.table_bytes)}` : "",
      eng.devices?.length ? `dev ${eng.devices.join(",")}` : "",
    ].filter(Boolean)
    if (state.length) lines.push([t("lora.detail.engine"), state.join(" · ")])
    const loads = [
      eng.loads != null ? `${eng.loads}×` : "",
      eng.load_ms != null ? `${eng.load_ms} ms` : "",
      eng.wait_ms != null ? `wait ${eng.wait_ms} ms` : "",
    ].filter(Boolean)
    if (loads.length) lines.push([t("lora.detail.loads"), loads.join(" · ")])
    if (eng.idle_s != null) {
      const used = eng.last_used != null ? `${agoText(eng.idle_s)} (last used ${agoText(eng.last_used)})` : agoText(eng.idle_s)
      lines.push([t("lora.detail.lastUsed"), used])
    }
  }
  const upd = a.update
  if (upd && (upd.available || upd.error || upd.checked_at != null)) {
    lines.push([
      t("lora.detail.update"),
      upd.error ? String(upd.error) : upd.available ? `→ ${shortRev(upd.latest)}` : shortRev(upd.latest),
    ])
  }
  return lines
}

export function AdapterTable({ rows, busy, handlers }: { rows: LoraAdapter[]; busy: boolean; handlers: AdapterTableHandlers }) {
  return (
    <section aria-label={t("shell.tab.lora")} className="glass-panel corner-bracket overflow-hidden">
      <div className="overflow-x-auto">
        <Table className="min-w-[860px] text-xs">
          <TableHeader>
            <TableRow className="border-border-line hover:bg-transparent">
              {[t("lora.col.adapter"), t("lora.col.source"), t("lora.col.state"), t("lora.col.vram"), t("lora.col.lastUsed"), t("lora.col.aliases"), ""].map((h, i) => (
                <TableHead key={i} className="whitespace-nowrap px-3 py-2 text-[10px] uppercase tracking-[0.05em] text-fg-3">
                  {h}
                </TableHead>
              ))}
            </TableRow>
          </TableHeader>
          <TableBody>
            {rows.map((a) => {
              const engine = engineChip(a)
              const loaded = a.engine?.state === "loaded"
              return (
                <TableRow key={a.id} className="border-border-line/60 align-top hover:bg-surface-2/60">
                  <TableCell className="px-3 py-2">
                    <div className="flex flex-col gap-1">
                      <b className="font-mono text-xs font-semibold text-fg">{a.id}</b>
                      {(a.about || a.kind) && <div className="max-w-[38ch] break-words text-[11px] leading-snug text-fg-3">{a.about || a.kind}</div>}
                      <InfoPopover title={a.id}>
                        <div className="flex flex-col gap-0.5">
                          {detailLines(a).map(([k, v]) => (
                            <div key={k} className="flex gap-2">
                              <span className="shrink-0 text-fg-3">{k}</span>
                              <span className="min-w-0 break-words text-fg-2">{v}</span>
                            </div>
                          ))}
                        </div>
                      </InfoPopover>
                    </div>
                  </TableCell>
                  <TableCell className="px-3 py-2 font-mono text-[11px] text-fg-2">
                    <div className="break-words">{whereText(a)}</div>
                    <div className="tnum text-fg-3">
                      {shortRev(a.revision)}
                      {a.rank ? ` · r${a.rank}` : ""}
                    </div>
                  </TableCell>
                  <TableCell className="px-3 py-2">
                    <div className="flex flex-wrap items-center gap-1">
                      <Chip tone={statusLevel(a.status)} className="normal-case">
                        {a.status ?? "-"}
                      </Chip>
                      <Chip tone={engine.tone} className="normal-case" title={engine.label}>
                        {engine.label}
                      </Chip>
                      {a.engine?.pinned && (
                        <Chip className="normal-case" title={t("lora.pinned")}>
                          {t("lora.pinned")}
                        </Chip>
                      )}
                    </div>
                  </TableCell>
                  <TableCell className="tnum px-3 py-2 font-mono text-[11px] text-fg-2">{loaded ? formatSize(a.engine?.vram_bytes) : "-"}</TableCell>
                  <TableCell className="tnum px-3 py-2 font-mono text-[11px] text-fg-2">{agoText(a.engine?.idle_s)}</TableCell>
                  <TableCell className="px-3 py-2">
                    <div className="flex max-w-[30ch] flex-wrap items-center gap-x-1 gap-y-0.5 font-mono text-[11px] text-fg-2">
                      {(a.aliases ?? []).length === 0 && "-"}
                      {(a.aliases ?? []).map((name) => (
                        <span key={name} className="inline-flex items-center gap-1">
                          {name}
                          {(a.looped ?? []).includes(name) && (
                            <Chip className="normal-case text-[9.5px]" title={t("aliases.loopedHint")}>
                              {t("lora.looped")}
                            </Chip>
                          )}
                        </span>
                      ))}
                    </div>
                  </TableCell>
                  <TableCell className="px-3 py-2">
                    <div className="flex flex-wrap items-center gap-1.5">
                      {a.update?.available && (
                        <Button size="sm" variant="outline" disabled={!canUpdate(a, busy)} onClick={() => handlers.onUpdate(a)}>
                          {t("lora.update", { rev: shortRev(a.update.latest) })}
                        </Button>
                      )}
                      {canLoad(a, busy) && (
                        <Button size="sm" variant="outline" onClick={() => handlers.onLoad(a)}>
                          {t("lora.load")}
                        </Button>
                      )}
                      {canUnload(a, busy) && (
                        <Button size="sm" variant="outline" onClick={() => handlers.onUnload(a)}>
                          {t("lora.unload")}
                        </Button>
                      )}
                      {a.update?.error && <div className="max-w-[34ch] break-words font-mono text-[10px] text-err">{a.update.error}</div>}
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
