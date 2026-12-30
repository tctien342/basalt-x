/** The docs beside the editor: searched, opened at a word or a check, and with examples that can be used. */
import { useEffect, useMemo, useRef, useState } from "react"
import { IconFilePlus, IconPlus } from "@tabler/icons-react"
import { cn } from "cn"

import { Button } from "@/components/ui/button"
import { SearchInput } from "@/components/ui/fields"
import { Empty, ErrorNote, Skeleton } from "@/components/ui/panel"
import { CopyButton, Markdown } from "@/features/models/bits"
import { errorText } from "@/features/models/domain"
import { searched, sectionFor, sectionsOf, type Section } from "./sections"
import { useDocs } from "./feed"

/** `at`: the word or check to open at; `n` counts up with each press, so the same word opens again. */
export function Docs({ at, insert, begin }: { at: { word: string; n: number }; /** null: the text cannot be changed. */ insert: ((code: string) => void) | null; begin(source: string, title: string): void }) {
  const feed = useDocs(), sections = useMemo(() => sectionsOf(feed.data ?? ""), [feed.data]), [query, setQuery] = useState(""), box = useRef<HTMLDivElement>(null)
  const found = searched(sections, query), aim = sectionFor(sections, at.word), [seen, setSeen] = useState(at.n)
  if (seen !== at.n) { setSeen(at.n); setQuery("") }
  useEffect(() => { if (aim && !query) box.current?.querySelector(`[data-section="${CSS.escape(aim.id)}"]`)?.scrollIntoView({ block: "start" }) }, [aim?.id, at.n]) // eslint-disable-line react-hooks/exhaustive-deps
  if (feed.data === undefined) return feed.error ? <ErrorNote action={<Button size="sm" onClick={feed.refresh}>Try again</Button>}>The docs did not load: {errorText(feed.error)}</ErrorNote> : <div aria-busy="true" className="grid gap-3"><Skeleton className="h-9" /><Skeleton className="h-40" /></div>
  return (
    <div className="flex h-full min-h-0 flex-col gap-3">
      <SearchInput label="Search the docs" value={query} onChange={(e) => setQuery(e.target.value)} />
      {at.word && !aim && !query ? <p role="status" className="text-sm text-fg-3">Nothing is written about <code className="font-mono">{at.word}</code>.</p> : null}
      {query ? <p role="status" className="sr-only">{found.length} sections found</p> : (
        <nav aria-label="Sections" className="flex max-h-24 flex-wrap gap-x-3 gap-y-0.5 overflow-y-auto text-sm">
          {sections.filter((s) => s.depth < 3).map((s) => <button key={s.id} type="button" className="min-h-7 rounded-sm text-fg-2 underline-offset-3 hover:text-fg hover:underline" onClick={() => box.current?.querySelector(`[data-section="${CSS.escape(s.id)}"]`)?.scrollIntoView({ block: "start" })}>{s.title}</button>)}
        </nav>
      )}
      <div ref={box} tabIndex={0} role="region" aria-label="Docs" className="min-h-0 flex-1 overflow-y-auto pr-1 max-lg:max-h-[70dvh]">
        {!sections.length ? <Empty title="No docs yet">This server has none.</Empty> : found.length ? found.map((s) => <Part key={s.id} s={s} marked={aim?.id === s.id && !query} insert={insert} begin={begin} />) : <Empty title="Nothing found">No section has all of these words.</Empty>}
      </div>
    </div>
  )
}

function Part({ s, marked, insert, begin }: { s: Section; marked: boolean; insert: ((code: string) => void) | null; begin(source: string, title: string): void }) {
  return (
    <section data-section={s.id} aria-label={s.title} className={cn("border-t border-line py-3 pl-3 first:border-t-0 first:pt-0", marked && "border-l-2 border-l-ember")}>
      <h3 className={cn("mb-1.5 font-semibold text-balance", s.depth < 3 && "text-lg")}>{s.title}</h3>
      {s.bits.map((b, i) => "text" in b ? <Markdown key={i} text={b.text} className="mb-2 text-pretty text-fg-2" /> : (
        <div key={i} className="mb-3 rounded-md border border-line bg-bg">
          <pre tabIndex={0} aria-label="Example" className="max-h-80 overflow-auto px-3 py-2 font-mono text-sm leading-6">{b.code}</pre>
          <div className="flex flex-wrap items-center gap-1.5 border-t border-line px-2 py-1.5">
            {b.whole ? <Button size="sm" onClick={() => begin(b.code.endsWith("\n") ? b.code : `${b.code}\n`, s.title)}><IconFilePlus />New template from this</Button> : b.lang.startsWith("jinja") ? <>
              {insert ? <Button size="sm" onClick={() => insert(b.code)}><IconPlus />Put in at the cursor</Button> : null}
              <Button size="sm" variant="ghost" onClick={() => begin(`${b.code}\n`, s.title)}><IconFilePlus />New template from this</Button>
            </> : null}
            <CopyButton text={b.code} what="the example" label="Copy the example" className="ml-auto" />
          </div>
        </div>
      ))}
    </section>
  )
}
