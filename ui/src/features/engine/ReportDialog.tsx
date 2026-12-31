/** "Share report": one run of the benchmark, or up to eight side by side, as a picture or as text. */
import { useEffect, useState } from "react"
import { IconMarkdown } from "@tabler/icons-react"

import { api } from "@/api/client"
import { draw as avatarOf } from "@/components/avatar"
import { Button } from "@/components/ui/button"
import { SelectMany } from "@/components/ui/select"
import { modelLooks } from "@/features/chat/store"
import { paint } from "@/features/picture/paint"
import { PictureDialog, type Making } from "@/features/picture/PictureDialog"
import { COLOURS, hash, lookOf, looksOf, partsOf } from "@/lib/avatar"
import { aliasName, fixed } from "@/lib/format"
import { atOnce, type Result } from "./bench"
import { copyText } from "./copy"
import { draw, plan, saidAloud, specOf, type Face } from "./picture"
import { markdown, MOST, reportOf } from "./report"

const keyOf = (r: Result) => String(r.id ?? r.at), WHEN = new Intl.DateTimeFormat("en-GB", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" })
const loaded = async (src: string) => { const i = new Image(); i.src = src; await i.decode(); return i }

/** The look that each name has everywhere; an alias that is gone gets one after all others. */
async function facesOf(names: string[]): Promise<Face[]> {
  const models = await api.models().then((r) => r.data ?? [], () => []), looks = modelLooks(models), gone = looksOf(names.filter((n) => !lookOf(looks, n)).map((name) => ({ name })))
  return Promise.all(names.map(async (n) => { const look = (lookOf(looks, n) ?? lookOf(gone, n))!; return { colour: COLOURS[partsOf(look)[1]], avatar: await avatarOf(look).then(loaded).catch(() => undefined) } }))
}

export function ReportDialog({ run, runs, base, onClose }: { /** The one that is open. */ run: Result; /** Every kept one, the newest first. */ runs: readonly Result[]; base?: string | null; onClose(): void }) {
  const [wanted, setWanted] = useState([keyOf(run)]), [faces, setFaces] = useState<{ of: string; all: Face[] } | null>(null)
  const chosen = runs.filter((r) => wanted.includes(keyOf(r))), report = reportOf(chosen.length ? chosen : [run], base), names = report.entries.map((e) => e.run.model).join("\n")
  useEffect(() => { let gone = false; void facesOf(names.split("\n")).then((all) => { if (!gone) setFaces({ of: names, all }) }); return () => { gone = true } }, [names])

  const make = async ({ shape, ground, canvas, signal }: Making) => {
    await Promise.all([400, 500, 600].map((w) => document.fonts.load(`${w} 40px Geist`)))
    signal.throwIfAborted()
    const p = plan(canvas.getContext("2d")!, report, shape), { picture, style } = await paint(ground, specOf(p, hash(names), 2), signal), tone = style.theme === "dark" ? "#141210" : "#f0ebe3"
    if (!signal.aborted) draw(canvas, report, p, faces?.of === names ? faces.all : report.entries.map(() => ({ colour: "" })), picture, style, tone, 2)
    picture.close(); signal.throwIfAborted()
  }
  const several = report.entries.length > 1
  return (
    <PictureDialog title="Share report" alt={saidAloud(report)} file={`basalt-benchmark-${(several ? `${report.entries.length}-runs` : report.entries[0].name).toLowerCase().replace(/[^a-z0-9]+/g, "-")}.png`}
      shapes={[{ value: "wide", label: "Wide" }, { value: "tall", label: "Tall" }, ...(several ? [{ value: "full" as const, label: "Every figure" }] : [])]}
      of={`${wanted.join(" ")} ${faces?.of === names}`} make={make} onClose={onClose}
      more={<Button onClick={() => void copyText(markdown(report), "Table copied")}><IconMarkdown />Copy as text</Button>}
      above={runs.length > 1 ? (
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5 text-sm">
          <label htmlFor="report-runs" className="text-fg-3">Runs in it, up to {MOST}</label>
          <SelectMany id="report-runs" className="w-96 max-w-full" most={MOST} value={wanted} onChange={(v) => { if (v.length) setWanted(v) }}
            options={runs.map((r) => ({ value: keyOf(r), title: `${aliasName(r.model, base)}, ${WHEN.format(r.at * 1000)}`, about: [`${fixed(r.rows.conv.tps, 0)} tok/s in conversation`, atOnce(r) > 1 ? `${atOnce(r)} at once` : "", r.shared ? "busy engine" : "", ...r.setup].filter(Boolean).join(", ") }))} />
        </div>
      ) : null} />
  )
}
