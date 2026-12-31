/** Texts of clients, tools and the model, shown as what they are: Markdown, code in colour, and a quiet word where a file was. They are strangers' texts: nothing in them runs or loads. */
import { memo, useEffect, useMemo, useState, useSyncExternalStore } from "react"
import { IconFile, IconPhoto } from "@tabler/icons-react"
import { cn } from "cn"

import { Button } from "@/components/ui/button"
import { LongList, useStay } from "@/components/ui/long-list"
import { Segmented } from "@/components/ui/segmented"
import { Code } from "@/features/chat/block"
import { Markdown } from "@/features/chat/markdown"
import { int } from "@/lib/format"
import { getAsSource, setAsSource } from "@/lib/storage"
import { givenOf, langName, readAs, sheets, startOf, withoutFiles, type Gone } from "./kinds"

/* ---------- rendered, or as it was sent ---------- */

let source: boolean | null = null
const readers = new Set<() => void>(), asSource = () => (source ??= getAsSource())
const useSource = () => useSyncExternalStore((f) => { readers.add(f); return () => { readers.delete(f) } }, asSource)
export function SourceSwitch({ className }: { className?: string }) {
  return <Segmented label="How texts are shown" className={className} value={useSource() ? "source" : "rendered"} options={[{ value: "rendered", label: "Rendered" }, { value: "source", label: "Source" }]}
    onChange={(v) => { source = v === "source"; setAsSource(source); for (const f of readers) f() }} />
}

/* ---------- words ---------- */

/** So much of a long text at a time, with room between for what one types. */
const BIT = 8000
function usePoured(text: string, live: boolean): string {
  const [n, setN] = useState(BIT), all = live || n >= text.length
  useEffect(() => { if (all) return; const t = setTimeout(() => setN(n + BIT)); return () => clearTimeout(t) }, [n, all])
  return all ? text : text.slice(0, n)
}

const FileGone = ({ of }: { of: Gone }) => {
  const picture = of.kind.startsWith("image"), Icon = picture ? IconPhoto : IconFile
  return <p className="my-1.5 flex items-center gap-1.5 text-sm text-fg-3"><Icon aria-hidden="true" className="size-4 shrink-0" />{picture ? "Picture" : "File"}{of.kind.includes("/") ? `, ${of.kind}` : ""}{of.size ? `, ${of.size} KB` : ""}. The server keeps texts only.</p>
}

const AsSent = ({ text }: { text: string }) => <pre className="font-mono text-sm break-words whitespace-pre-wrap">{text}</pre>

/** Words of a person or a model. `name`: its own within the row. `live`: it is being written. */
export const Prose = memo(function Prose({ text, name = "text", live = false, fold = 3000, className }: { text: string; name?: string; live?: boolean; fold?: number; className?: string }) {
  const raw = useSource(), [open, setOpen] = useStay(name, false), long = !live && text.length > fold * 1.25
  const want = long && !open ? startOf(text, fold) : text, shown = usePoured(want, live), parts = useMemo(() => (raw ? [shown] : withoutFiles(shown)), [raw, shown])
  return (
    <div className={cn("max-w-192 min-w-0", className)}>
      {parts.map((p, i) => (typeof p !== "string" ? <FileGone key={i} of={p} /> : raw ? <AsSent key={i} text={p} /> : <Markdown key={i} text={p} writing={(live || shown !== want) && i === parts.length - 1} drawn={false} mend={false} />))}
      {long ? <Fold open={open} onOpen={setOpen} length={text.length} /> : null}
    </div>
  )
})
const Fold = ({ open, onOpen, length }: { open: boolean; onOpen(to: boolean): void; length: number }) => (
  <Button size="sm" variant="ghost" className="mt-1 -ml-2.5" aria-expanded={open} onClick={() => onOpen(!open)}>{open ? "Show less" : `Show all ${int(length)} characters`}</Button>
)

/* ---------- what tools were given and gave ---------- */

/** Longer code stays without colours: reading it would hold the page. */
const COLOURED = 30_000, START = 1600
const PRE = "max-h-96 overflow-auto rounded-md bg-raised px-3 py-2 font-mono text-sm break-words whitespace-pre-wrap"

/** Text of a tool, folded when it is long. `lang`: what the call says of it. */
export function Output({ text, cut = 0, label, lang }: { text: string; cut?: number; label?: string; lang?: string }) {
  const raw = useSource(), [open, setOpen] = useStay(label ?? "output", false), read = useMemo(() => (raw ? { text, lang: "" } : readAs(text, lang)), [raw, text, lang])
  const long = read.text.length > START * 1.25, shown = (long && !open ? startOf(read.text, START) : read.text) || "(nothing)", colour = shown.length <= COLOURED ? read.lang : "", is = langName(read.lang)
  return (
    <div className="min-w-0">
      {label || is ? <p className="mb-1 text-sm text-fg-3">{[label, is].filter(Boolean).join(", ")}</p> : null}
      {colour ? <div className={cn("md-code", CODE)}><Code lang={colour} text={shown} settled /></div> : <pre tabIndex={0} aria-label={label} className={PRE}>{shown}</pre>}
      {long ? <Fold open={open} onOpen={setOpen} length={read.text.length} /> : null}
      {cut ? <p className="mt-1 text-sm text-fg-3">The engine kept the start; {int(cut)} more characters followed.</p> : null}
    </div>
  )
}
const CODE = "[&>pre]:max-h-96 [&>pre]:overflow-auto [&>pre]:rounded-md [&>pre]:bg-raised [&>pre]:px-3 [&>pre]:py-2 [&>pre]:font-mono [&>pre]:text-sm [&>pre]:break-words [&>pre]:whitespace-pre-wrap"

/** What a tool was given: a command, a change or a file as such, the rest as names and values. */
export function Given({ name, raw }: { name: string; raw: string }) {
  const asSent = useSource(), given = useMemo(() => (asSent ? null : givenOf(name, raw)), [asSent, name, raw])
  if (!given) return raw ? <Output text={raw} /> : null
  return (
    <div className="grid gap-2.5">
      {given.short.length ? (
        <dl className="grid grid-cols-[auto_minmax(0,1fr)] gap-x-4 gap-y-1 text-sm">
          {given.short.map(([k, v]) => <div key={k} className="contents"><dt className="text-fg-3">{k}</dt><dd className="font-mono break-words whitespace-pre-wrap">{v}</dd></div>)}
        </dl>
      ) : null}
      {given.long.map((p) => <Output key={p.label} label={p.label} text={p.text} lang={p.lang} />)}
    </div>
  )
}

/** A whole body as it was sent, however long: only the lines near the view are drawn. */
export function Sheets({ text, json }: { text: string; json: boolean }) {
  const all = useMemo(() => sheets(text).map((part, i) => ({ part, i })), [text])
  return (
    <LongList items={all} keyOf={(s) => String(s.i)} guess={1600}>
      {({ part }) => <div className="md-code [&>pre]:font-mono [&>pre]:text-sm [&>pre]:break-words [&>pre]:whitespace-pre-wrap"><Code lang={json && part.length <= COLOURED ? "json" : ""} text={part} settled /></div>}
    </LongList>
  )
}
