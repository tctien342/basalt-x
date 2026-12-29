/** The files of a skill as in an editor for code: the folders on the left, the open file on the right. */
import { useEffect, useState } from "react"
import { IconBraces, IconBrandJavascript, IconBrandPython, IconChevronRight, IconFile, IconFilePlus, IconMarkdown, IconPencil, IconPlayerPlay, IconTerminal2, IconTrash } from "@tabler/icons-react"
import { cn } from "cn"

import { api } from "@/api/client"
import { Button } from "@/components/ui/button"
import { Field, Input } from "@/components/ui/fields"
import { Panel } from "@/components/ui/panel"
import { Segmented } from "@/components/ui/segmented"
import { toast } from "@/components/ui/toast"
import { CodeEditor } from "@/features/script/CodeEditor"
import { commandOf, starter } from "@/features/script/complete"
import { int } from "@/lib/format"
import { Markdown } from "./bits"
import { MD, pathError, textOf, treeOf, withText, type Entry, type SkillDraft } from "./skillDraft"
import type { Part } from "./SkillStudio"

const ICONS: [RegExp, typeof IconFile][] = [[/\.(md|markdown|mdx)$/i, IconMarkdown], [/\.py$/i, IconBrandPython], [/\.(js|mjs|cjs|jsx|ts|tsx)$/i, IconBrandJavascript], [/\.(sh|bash|zsh)$/i, IconTerminal2], [/\.(jsonl?|ya?ml|toml)$/i, IconBraces]]
const icon = (path: string) => { const Icon = ICONS.find(([end]) => end.test(path))?.[1] ?? IconFile; return <Icon aria-hidden="true" className="size-4 shrink-0" /> }

interface Tree { shown: string; closed: readonly string[]; fold(path: string): void; open(path: string): void; broken(path: string): boolean; changed(path: string): boolean }

function Level({ list, depth, tree }: { list: Entry[]; depth: number; tree: Tree }) {
  const row = "flex min-h-8 w-full items-center gap-1.5 pr-2 text-left font-mono text-sm transition-colors hover:bg-raised hover:text-fg focus-visible:outline-offset-[-2px]"
  const pad = { paddingLeft: `${depth * 0.875 + 0.5}rem` }
  return list.map((e) => {
    if (e.inside) {
      const isOpen = !tree.closed.includes(e.path)
      return (
        <li key={`${e.path}/`}>
          <button type="button" aria-expanded={isOpen} aria-label={`Folder ${e.path}`} style={pad} onClick={() => tree.fold(e.path)} className={cn(row, "text-fg-2")}>
            <IconChevronRight aria-hidden="true" className={cn("size-4 shrink-0 transition-transform", isOpen && "rotate-90")} /><span className="truncate">{e.name}</span>
          </button>
          {isOpen ? <ul><Level list={e.inside} depth={depth + 1} tree={tree} /></ul> : null}
        </li>
      )
    }
    const here = e.path === tree.shown, bad = tree.broken(e.path)
    return (
      <li key={e.path}>
        <button type="button" aria-label={`${e.path}${bad ? ", has a problem" : ""}`} title={e.path} aria-current={here ? "true" : undefined} style={pad} onClick={() => tree.open(e.path)}
          className={cn(row, here ? "bg-raised text-fg shadow-[inset_2px_0_var(--ember)]" : "text-fg-2", bad && "text-err")}>
          {icon(e.path)}<span className="min-w-0 flex-1 truncate">{e.name}</span>
          {tree.changed(e.path) ? <span title="Not saved yet" className="size-1.5 shrink-0 rounded-full bg-ember" /> : null}
        </button>
      </li>
    )
  })
}

export function Files({ draft, saved, set, shown, setOpen, wrong, use }: Part & { /** null: the skill is new. */ saved: SkillDraft | null; shown: string; setOpen(path: string): void; /** Puts a command into the try; null: nothing runs. */ use: ((command: string) => void) | null }) {
  // a name being typed: of a new file, or another one for the open file
  const [naming, setNaming] = useState<{ as: "add" | "rename"; path: string; tried: boolean } | null>(null), [view, setView] = useState<"write" | "preview">("write"), [closed, setClosed] = useState<string[]>([])
  const text = textOf(draft, shown) ?? "", markdown = /\.(md|markdown|mdx)$/i.test(shown), command = commandOf(shown)
  const why = naming ? pathError(naming.path.trim(), draft.files.map((f) => f.path).filter((p) => naming.as === "add" || p !== shown)) : ""
  const broken = (path: string) => (path === MD ? !!(wrong.body || wrong.files) : !!wrong[`file:${path}`])
  const [tokens, setTokens] = useState<{ body: number; line: number } | null>(null)
  const { name, description, body } = draft
  useEffect(() => {
    const ctl = new AbortController()
    const wait = setTimeout(() => void api.skills.tokens({ name, description, body }, ctl.signal).then((got) => setTokens(got as { body: number; line: number }), () => { if (!ctl.signal.aborted) setTokens(null) }), 500)
    return () => { clearTimeout(wait); ctl.abort() }
  }, [name, description, body])
  const go = (path: string) => { setOpen(path); setNaming(null); setView("write") }
  const done = () => {
    if (!naming) return
    if (why) return setNaming({ ...naming, tried: true })
    const path = naming.path.trim()
    set({ files: naming.as === "add" ? [...draft.files, { path, text: starter(path) }] : draft.files.map((f) => (f.path === shown ? { ...f, path } : f)) })
    setClosed(closed.filter((f) => !path.startsWith(`${f}/`)))
    go(path)
  }
  const drop = () => {
    const was = draft.files
    set({ files: was.filter((f) => f.path !== shown) })
    setOpen(MD)
    toast(`Deleted ${shown}`, { action: { label: "Undo", run: () => { set({ files: was }); setOpen(shown) } } })
  }
  const tree: Tree = {
    shown, closed, broken, open: go, fold: (path) => setClosed(closed.includes(path) ? closed.filter((p) => p !== path) : [...closed, path]),
    changed: (path) => !!saved && textOf(saved, path) !== textOf(draft, path),
  }
  return (
    <Panel title="Files" note="SKILL.md is what the model reads first; it sees the first line of each script's docstring or comment beside its name">
      {naming ? (
        <div className="mb-3 flex flex-wrap items-start gap-2">
          <Field className="min-w-0 flex-1 basis-60" label={naming.as === "add" ? "Path of the new file" : `New path of ${shown}`} error={naming.tried && why ? why : undefined}>
            {(c) => <Input {...c} autoFocus autoComplete="off" autoCapitalize="off" spellCheck={false} className="font-mono" value={naming.path} onChange={(e) => setNaming({ ...naming, path: e.target.value })}
              onKeyDown={(e) => { if (e.key === "Enter") { e.preventDefault(); done() } else if (e.key === "Escape") { e.preventDefault(); setNaming(null) } }} />}
          </Field>
          <div className="flex gap-2 pt-6"><Button onClick={done}>{naming.as === "add" ? "Add" : "Rename"}</Button><Button variant="ghost" onClick={() => setNaming(null)}>Cancel</Button></div>
        </div>
      ) : null}
      <div className="grid overflow-hidden rounded-md border border-line-strong bg-bg md:h-[min(70dvh,46rem)] md:grid-cols-[14rem_minmax(0,1fr)]">
        <div className="flex min-h-0 flex-col border-line max-md:border-b md:border-r">
          <div className="flex min-h-10 items-center justify-between border-b border-line pr-1 pl-3 text-sm text-fg-3">
            <span className="num">{draft.files.length + 1} {draft.files.length ? "files" : "file"}</span>
            <Button size="sm" variant="ghost" onClick={() => setNaming({ as: "add", path: shown.includes("/") ? shown.slice(0, shown.lastIndexOf("/") + 1) : "scripts/", tried: false })}><IconFilePlus />Add file</Button>
          </div>
          <ul aria-label="Files of the skill" className="min-h-0 flex-1 overflow-y-auto py-1 max-md:max-h-56"><Level list={treeOf([MD, ...draft.files.map((f) => f.path)])} depth={0} tree={tree} /></ul>
        </div>
        <div className="flex min-h-0 min-w-0 flex-col">
          <div className="flex min-h-10 flex-wrap items-center gap-1 border-b border-line py-1 pr-1 pl-3">
            <p className="min-w-0 flex-1 font-mono text-sm text-fg-2 [overflow-wrap:anywhere]">{shown}</p>
            {markdown ? <Segmented<"write" | "preview"> label="How it is shown" value={view} onChange={setView} options={[{ value: "write", label: "Write" }, { value: "preview", label: "Preview" }]} /> : null}
            {command && use ? <Button size="sm" variant="ghost" title={command} onClick={() => use(`${command} `)}><IconPlayerPlay />Use in the try</Button> : null}
            {shown !== MD ? <><Button size="sm" variant="ghost" onClick={() => setNaming({ as: "rename", path: shown, tried: false })}><IconPencil />Rename</Button><Button size="sm" variant="ghost" onClick={drop}><IconTrash />Delete file</Button></> : null}
          </div>
          <div className="min-h-0 flex-1 max-md:h-96 max-md:flex-none">
            {markdown && view === "preview" ? <div className="h-full overflow-y-auto px-4 py-3">{text.trim() ? <Markdown text={text} /> : <p className="text-sm text-fg-3">Nothing to show yet.</p>}</div>
              : <CodeEditor path={shown} text={text} invalid={broken(shown)} around={draft} setText={(v) => set(shown === MD ? { body: v } : { files: withText(draft, shown, v).files })} />}
          </div>
        </div>
      </div>
      {broken(shown) ? <p role="alert" className="mt-1.5 text-sm text-err">{shown === MD ? wrong.body ?? wrong.files : wrong[`file:${shown}`]}</p> : null}
      <p className="num mt-2 text-sm text-pretty text-fg-3">
        {shown !== MD ? `${int(new TextEncoder().encode(text).length)} bytes. The model can read it, and a command can run or open it.`
          : tokens ? `SKILL.md is ${int(tokens.body)} tokens, read when the model loads the skill. Its line in the list of skills is ${int(tokens.line)} tokens, read with every request.` : "Counting its tokens…"}
        <span className="max-md:hidden"> Ctrl+Space completes, Ctrl+F searches, Ctrl+S saves; Esc then Tab leaves the editor.</span>
      </p>
    </Panel>
  )
}
