// A fenced block of a reply: code in colour, and a diagram, a chart or a page shown as what it is, with its source one press away.
import { lazy, memo, Suspense, useEffect, useLayoutEffect, useMemo, useRef, useState, type ReactNode } from "react"
import { IconAlertTriangle, IconArrowsMaximize, IconArrowsMinimize, IconCopy, IconDeviceMobile, IconDownload, IconReload } from "@tabler/icons-react"
import { cn } from "cn"

import { Button, IconButton } from "@/components/ui/button"
import { Segmented } from "@/components/ui/segmented"
import { AskToEdit } from "./ask-to-edit"
import { copy, download } from "./copy"
import { fixOf, isAsked, patches, pathOf, type Broken, type Kind } from "./fix"
import { createCode, inTurn, languages } from "./highlight"
import { isPage } from "./preview"
import { SendWhile } from "./send-while"
import type { Mode } from "./steer"
import { chat, useChat } from "./threads"

const Diagram = lazy(() => import("./diagram"))
const PlotView = lazy(() => import("./plot-view"))
const PageView = lazy(() => import("./page-view"))
const Written = lazy(() => import("./file-view").then((m) => ({ default: m.Written })))

type View = "shown" | "table" | "code"

/** By what the block is called; `NAMES` of the languages with their file ending. */
const NAMES: Record<string, [string, string]> = {
  js: ["JavaScript", "js"], javascript: ["JavaScript", "js"], jsx: ["JSX", "jsx"], ts: ["TypeScript", "ts"], typescript: ["TypeScript", "ts"], tsx: ["TSX", "tsx"], py: ["Python", "py"], python: ["Python", "py"],
  sh: ["Shell", "sh"], bash: ["Bash", "sh"], shell: ["Shell", "sh"], zsh: ["Shell", "sh"], powershell: ["PowerShell", "ps1"], c: ["C", "c"], cpp: ["C++", "cpp"], "c++": ["C++", "cpp"], cuda: ["CUDA", "cu"], cs: ["C#", "cs"], csharp: ["C#", "cs"],
  go: ["Go", "go"], rust: ["Rust", "rs"], rs: ["Rust", "rs"], java: ["Java", "java"], kotlin: ["Kotlin", "kt"], swift: ["Swift", "swift"], dart: ["Dart", "dart"], ruby: ["Ruby", "rb"], php: ["PHP", "php"], lua: ["Lua", "lua"], sql: ["SQL", "sql"],
  json: ["JSON", "json"], yaml: ["YAML", "yaml"], yml: ["YAML", "yaml"], toml: ["TOML", "toml"], xml: ["XML", "xml"], css: ["CSS", "css"], scss: ["SCSS", "scss"], md: ["Markdown", "md"], markdown: ["Markdown", "md"], diff: ["Diff", "diff"], dockerfile: ["Dockerfile", "dockerfile"],
  html: ["HTML", "html"], htm: ["HTML", "html"], svg: ["SVG", "svg"], mermaid: ["Mermaid", "mmd"], mmd: ["Mermaid", "mmd"], chart: ["Chart", "json"], chartjs: ["Chart", "json"], "chart.js": ["Chart", "json"], text: ["Text", "txt"], txt: ["Text", "txt"], "": ["Text", "txt"],
}
const nameOf = (path: string) => path.split("/").at(-1)!
function kindOf(lang: string, text: string): Kind | null {
  if (lang === "mermaid" || lang === "mmd") return "diagram"
  if (lang === "chart" || lang === "chartjs" || lang === "chart.js") return "chart"
  return lang === "html" || lang === "htm" || lang === "svg" || (lang === "xml" && /^\s*<svg\b/i.test(text)) ? "page" : null
}
const SHOWN: Record<Kind | "file", string> = { diagram: "Diagram", chart: "Chart", page: "Preview", file: "Preview" }
/** Shown as what they are when the model sent them as a file; in a reply's own words they are an example to copy. */
const FILES: Record<string, string> = { md: "md", markdown: "md", csv: "csv" }
/** Read as this language. */
const READ: Record<string, string> = { chart: "json", chartjs: "json", "chart.js": "json", svg: "xml", htm: "xml" }

/** `calm`: several long ones come at once. They stand there plain, and get their colours one after another. */
export function Code({ lang, text, settled, calm = false }: { lang: string; text: string; settled: boolean; calm?: boolean }) {
  const box = useRef<HTMLElement>(null), view = useRef<ReturnType<typeof createCode>>(null), [ready, setReady] = useState(() => !languages())
  useEffect(() => { let on = true; void languages()?.then(() => { if (on) setReady(true) }); return () => { on = false } }, [])
  useLayoutEffect(() => {
    const mine = view.current ??= createCode(box.current!), as = READ[lang] ?? lang
    if (!calm || !settled) return mine.draw(as, text, settled)
    mine.draw("", text, true)
    return inTurn(() => mine.draw(as, text, true))
  }, [lang, text, settled, calm, ready])
  return <pre tabIndex={0}><code ref={box} /></pre>
}

/** The whole screen for one block, by the browser: a page in it goes on running, as it is not made anew. */
function useFull() {
  const box = useRef<HTMLDivElement>(null), [full, setFull] = useState(false)
  useEffect(() => {
    const tell = () => setFull(!!box.current && document.fullscreenElement === box.current)
    document.addEventListener("fullscreenchange", tell)
    return () => document.removeEventListener("fullscreenchange", tell)
  }, [])
  return { box, full, can: typeof document !== "undefined" && !!document.fullscreenEnabled, turn: () => void (full ? document.exitFullscreen() : box.current?.requestFullscreen())?.catch(() => {}) }
}

/** `file`: it is shown in a window of its own, `onAsked` closes that. A file is only mended as a file. */
function Problem({ of, file, mend, onAsked }: { of: Broken; file: boolean; mend: boolean; onAsked?(): void }) {
  const busy = useChat((s) => s.busy), folder = useChat(patches), { kind, lang, text, why } = of
  const path = useMemo(() => pathOf({ kind, lang, text, why, path: of.path }), [kind, lang, text, why, of.path]), asked = useChat((s) => isAsked(s, path, why))
  const ask = async (mode: Mode = "next") => {
    const mine = chat(), said = await fixOf(mine.get(), of)
    onAsked?.()
    void mine.say(said.text, mode, said.files)
  }
  return (
    <div role="status" className="flex flex-wrap items-start gap-x-3 gap-y-2 border-t border-line px-3 py-2.5 text-sm text-fg-2">
      <IconAlertTriangle aria-hidden="true" className="mt-0.5 size-4 shrink-0 text-warn" />
      <p className="min-w-0 flex-1 font-mono text-xs/5 whitespace-pre-wrap [font-variant-ligatures:none] [overflow-wrap:anywhere]">{why}</p>
      {!mend || (file && !folder) ? null
        : asked ? <Button size="sm" disabled>Asked for a fix</Button>
        : busy ? <SendWhile press off={false} files={folder} onSend={(mode) => void ask(mode)}>Ask for a fix</SendWhile>
        : <Button size="sm" onClick={() => void ask()}>Ask for a fix</Button>}
    </div>
  )
}

const Wait = ({ children }: { children: ReactNode }) => <p className="grid min-h-40 place-items-center text-sm text-fg-3">{children}</p>

/** `settled`: nothing more comes. Until then a block is code, whatever it becomes. `file`: it is a file in its own window, which has the download, and not a part of the reply. `path`: where the model has it, when it sent it as a file. `onAsked`: the user asked for a fix. `mend`: a fix can be asked for in the open chat. `edits`: so can a change (edit.ts). */
export const Block = memo(function Block({ lang: called, text, settled, drawn, file = false, path, mend = true, edits = false, onAsked }: { lang: string; text: string; settled: boolean; drawn: boolean; file?: boolean; path?: string; mend?: boolean; edits?: boolean; onAsked?(): void }) {
  const lang = called.toLowerCase().replace(/^\{?\.?|\}$/g, ""), whole = drawn && settled && !!text.trim(), kind = whole ? kindOf(lang, text) : null
  const written = whole && path && !file ? FILES[lang] : undefined, seen = kind ?? (written ? "file" : null)
  const [choice, setChoice] = useState<View | null>(null), [failed, setFailed] = useState<{ of: string; why: string } | null>(null)
  const [narrow, setNarrow] = useState(false), [runs, setRuns] = useState(0), { box, full, can, turn } = useFull()
  const why = failed?.of === text ? failed.why : "", broken = !!why && kind !== "page"
  const view: View = !seen || broken ? "code" : choice ?? (kind === "page" && !isPage(text) ? "code" : "shown")
  const fail = (reason: string) => setFailed({ of: text, why: reason })
  const [name, ending] = NAMES[lang] ?? [called, /^[a-z0-9]{1,8}$/.test(lang) ? lang : "txt"]
  const at = edits && whole ? path ?? (kind ? pathOf({ kind, lang, text, why: "" }) : undefined) : undefined
  const save = () => {
    const svg = kind === "diagram" && view === "shown" ? box.current?.querySelector("svg.mermaid") : null
    if (svg) void import("./diagram").then((m) => download("diagram.svg", m.standalone(svg as SVGSVGElement), "image/svg+xml"))
    else download(written ? nameOf(path!) : `${kind === "page" ? "page" : kind ?? "code"}.${ending}`, text, "text/plain")
  }
  return (
    <div ref={box} className="md-code" data-view={view}>
      <div className="md-code-hd @container">
        {seen && !broken ? (
          <Segmented<View> label="Show as" value={view} onChange={setChoice} className="-ml-2" options={[{ value: "shown", label: SHOWN[seen] }, ...(kind === "chart" ? [{ value: "table" as const, label: "Table" }] : []), { value: "code", label: "Code" }]} />
        ) : <span className="md-lang">{name}</span>}
        <span className="ml-auto flex">
          {at ? <AskToEdit slim shown={{ name: nameOf(at), text, path: at }} /> : null}
          {kind === "page" && view === "shown" ? (
            <>
              <IconButton label={narrow ? "Full width" : "Width of a phone"} size="sm" aria-pressed={narrow} className={cn("max-sm:hidden", narrow && "bg-raised text-fg")} onClick={() => setNarrow(!narrow)}><IconDeviceMobile /></IconButton>
              <IconButton label="Run again" size="sm" onClick={() => { setFailed(null); setRuns(runs + 1) }}><IconReload /></IconButton>
            </>
          ) : null}
          {settled && !file ? <IconButton label={kind === "diagram" && view === "shown" ? "Download as SVG" : "Download"} size="sm" onClick={save}><IconDownload /></IconButton> : null}
          <IconButton label="Copy code" size="sm" onClick={() => void copy(text)}><IconCopy /></IconButton>
          {can && kind && !broken ? <IconButton label={full ? "Leave full screen" : "Full screen"} size="sm" onClick={turn}>{full ? <IconArrowsMinimize /> : <IconArrowsMaximize />}</IconButton> : null}
        </span>
      </div>
      {view === "code" ? <Code lang={lang} text={text} settled={settled} /> : (
        <Suspense fallback={<Wait>Loading…</Wait>}>
          {kind === "diagram" ? <Diagram source={text} full={full} onFail={fail} /> : kind === "chart" ? <PlotView source={text} table={view === "table"} full={full} onFail={fail} />
            : written ? <Written text={text} ext={written} /> : <PageView key={runs} source={text} narrow={narrow} full={full} onFail={fail} />}
        </Suspense>
      )}
      {kind && (broken || (why && view === "shown")) ? <Problem of={{ kind, lang, text, why, path }} file={file} mend={mend} onAsked={onAsked} /> : null}
    </div>
  )
})
