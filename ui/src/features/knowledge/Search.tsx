/** Try a search, on one source or over all: what the model would find for a question. */
import { useEffect, useRef, useState, type FormEvent } from "react"
import { Link, useSearchParams } from "react-router"
import { IconExternalLink } from "@tabler/icons-react"

import { api } from "@/api/client"
import { Rows } from "@/components/motion"
import { Button } from "@/components/ui/button"
import { SearchInput } from "@/components/ui/fields"
import { Sheet } from "@/components/ui/overlay"
import { Empty, ErrorNote, Panel, Skeleton } from "@/components/ui/panel"
import { Markdown } from "@/features/models/bits"
import { errorText } from "@/features/models/domain"
import { apart, dayOf, excerpt, foundLine, marked, unheaded, wordsOf, type Found, type Passage, type PassageAt } from "./lookUp"
import type { Source } from "./domain"


export const Marked = ({ text, words }: { text: string; words: string[] }) => marked(text, words).map((p, i) => (p.found ? <mark key={i}>{p.text}</mark> : <span key={i}>{p.text}</span>))
const isWeb = (link: string | null | undefined): link is string => /^https?:\/\//i.test(link ?? "")

/** The question stands in the route (`?ask=`), so that a search can be linked to. */
export function TrySearch({ source }: { source?: Source }) {
  const [route, setRoute] = useSearchParams(), [query, setQuery] = useState(route.get("ask") ?? ""), [got, setGot] = useState<{ asked: string; found?: Found; error?: string } | null>(null)
  const [busy, setBusy] = useState(false), [open, setOpen] = useState<Passage | null>(null), running = useRef<AbortController | null>(null)
  const search = async (asked: string) => {
    running.current?.abort()
    const mine = (running.current = new AbortController())
    setBusy(true)
    try {
      const found = (await api.knowledge.search({ query: asked, ...(source ? { sources: [source.id] } : {}) }, mine.signal)) as Found
      if (!mine.signal.aborted) setGot({ asked, found })
    } catch (e) {
      if (!mine.signal.aborted) setGot({ asked, error: errorText(e) })
    } finally {
      if (!mine.signal.aborted) setBusy(false)
    }
  }
  const first = useRef(route.get("ask")?.trim())
  useEffect(() => {
    if (first.current) void search(first.current)
    return () => running.current?.abort()
    // once: later searches are asked for
  }, []) // eslint-disable-line react-hooks/exhaustive-deps
  const submit = (e: FormEvent) => {
    e.preventDefault()
    const asked = query.trim()
    if (!asked) return
    setRoute((was) => { const next = new URLSearchParams(was); next.set("ask", asked); return next }, { replace: true })
    void search(asked)
  }
  const words = wordsOf(got?.asked ?? ""), found = got?.found
  return (
    <Panel title="Try a search" note={source ? "What the model would find here" : "What the model would find, in all sources"}>
      <form role="search" onSubmit={submit} className="flex gap-2">
        <SearchInput label="Ask as the model would" className="min-w-0 flex-1" maxLength={500} value={query} onChange={(e) => setQuery(e.target.value)} />
        <Button type="submit" disabled={!query.trim() || busy}>{busy ? "Searching…" : "Search"}</Button>
      </form>
      {got?.error ? <div className="mt-3"><ErrorNote>The search failed: {got.error}</ErrorNote></div> : null}
      {found ? (
        <>
          <p role="status" className="num mt-3 text-sm text-fg-3">{foundLine(found)}{found.reranked === undefined ? null : <>. <Link to="/engine/settings?open=knowledge" className="rounded-sm underline underline-offset-3 hover:text-fg">Change how many</Link></>}</p>
          {found.passages.length ? (
            <Rows as="ol" label="Passages found" className="mt-1 divide-y divide-line">
              {found.passages.map((p) => (
                <li key={p.id} className="py-3 last:pb-0">
                  <button type="button" onClick={() => setOpen(p)} className="block max-w-full rounded-sm text-left font-medium underline-offset-3 [overflow-wrap:anywhere] hover:underline"><Marked text={p.heading || p.title} words={words} /></button>
                  <Place p={p} source={!source} />
                  <p className="mt-1 max-w-192 text-sm text-pretty text-fg-2 [overflow-wrap:anywhere]"><Marked text={excerpt(unheaded(p.text, p.heading || p.title), words)} words={words} /></p>
                </li>
              ))}
            </Rows>
          ) : <Empty title="No passage fits" className="py-6">Try the words that the documentation itself uses.</Empty>}
        </>
      ) : null}
      {open ? <Opened key={open.id} p={open} words={words} onClose={() => setOpen(null)} /> : null}
    </Panel>
  )
}

/** Where a passage stands: its set, page, link and date. */
function Place({ p, source }: { p: Pick<Passage, "title" | "heading" | "link" | "at"> & { source_name?: string }; source?: boolean }) {
  const page = p.title && p.title !== p.heading ? p.title : ""
  return (
    <p className="num flex flex-wrap items-center gap-x-3 text-sm text-fg-3">
      {source && p.source_name ? <span>{p.source_name}</span> : null}
      {isWeb(p.link) ? <a href={p.link} title={p.link} target="_blank" rel="noopener noreferrer" className="inline-flex min-w-0 items-center gap-1 underline underline-offset-3 [overflow-wrap:anywhere] hover:text-fg">{page || p.link.split("/")[2]}<IconExternalLink aria-hidden="true" className="size-3.5 shrink-0" /></a> : page ? <span>{page}</span> : null}
      {p.at ? <span>{dayOf(p.at)}</span> : null}
    </p>
  )
}

/** Markdown with the found words marked in it. It is drawn once: the text of a passage does not change while it is open. */
function MarkedPage({ text, words }: { text: string; words: string[] }) {
  const box = useRef<HTMLDivElement>(null)
  useEffect(() => {
    const walk = document.createTreeWalker(box.current!, NodeFilter.SHOW_TEXT), nodes: Text[] = []
    while (walk.nextNode()) if (!walk.currentNode.parentElement?.closest("mark, button")) nodes.push(walk.currentNode as Text)
    for (const node of nodes) {
      const parts = marked(node.data, words)
      if (parts.some((x) => x.found)) node.replaceWith(...parts.map((x) => { if (!x.found) return x.text; const el = document.createElement("mark"); el.textContent = x.text; return el }))
    }
  }, []) // eslint-disable-line react-hooks/exhaustive-deps
  return <div ref={box}><Markdown text={text} /></div>
}

type Piece = Pick<Passage, "id" | "heading" | "text">
/** A passage with what stands around it in its page. */
function Opened({ p, words, onClose }: { p: Passage; words: string[]; onClose(): void }) {
  // `before` and `after`: the outermost piece shown, when there is more beyond it
  const [parts, setParts] = useState<{ list: Piece[]; before: string | null; after: string | null } | null>(null), [error, setError] = useState(""), [busy, setBusy] = useState(false)
  const load = async (id: string, side?: "before" | "after") => {
    setBusy(true); setError("")
    try {
      // two on each side are asked for and the nearer is shown: the other tells that there is more
      const got = (await api.knowledge.passage(id, 2)) as PassageAt, near = got.around ?? { before: [], after: [] }, own: Piece = { id: got.id, heading: got.heading, text: got.text }
      const before = near.before.slice(-1), after = near.after.slice(0, 1), moreBefore = near.before.length > 1 ? before[0].id : null, moreAfter = near.after.length > 1 ? after[0].id : null
      setParts((was) => !was || !side ? { list: [...before, own, ...after], before: moreBefore, after: moreAfter }
        : side === "before" ? { ...was, list: [...before, ...was.list], before: moreBefore } : { ...was, list: [...was.list, ...after], after: moreAfter })
    } catch (e) { setError(errorText(e)) } finally { setBusy(false) }
  }
  useEffect(() => { void load(p.id) }, []) // eslint-disable-line react-hooks/exhaustive-deps
  const here = useRef<HTMLElement>(null), there = !!parts
  useEffect(() => { if (there) here.current?.scrollIntoView?.({ block: "center" }) }, [there])
  return (
    <Sheet open onOpenChange={(o) => { if (!o) onClose() }} title={p.heading || p.title} description={p.source_name} className="max-w-180">
      <Place p={p} />
      {error ? <div className="mt-3"><ErrorNote>What stands around it did not load: {error}</ErrorNote></div> : null}
      {parts?.before ? <Button size="sm" className="mt-3" disabled={busy} onClick={() => void load(parts.before!, "before")}>Show more before it</Button> : null}
      <div className="mt-3 flex flex-col gap-4">
        {!parts && !error ? <Skeleton className="h-24" /> : null}
        {apart(parts?.list ?? [{ id: p.id, heading: p.heading, text: p.text }], p.id).map((x) => (
          <section key={x.id} ref={x.id === p.id ? here : undefined} aria-label={x.id === p.id ? "The passage" : "Beside it"} className={x.id === p.id ? "border-l-2 border-ok pl-4" : "pl-4.5 text-fg-3"}>
            {x.id !== p.id && x.heading && x.heading !== p.heading ? <p className="mb-1 text-sm font-medium">{x.heading}</p> : null}
            {x.id === p.id ? <MarkedPage text={unheaded(x.text, p.heading || p.title)} words={words} /> : <Markdown text={unheaded(x.text, x.heading)} />}
          </section>
        ))}
      </div>
      {parts?.after ? <Button size="sm" className="mt-3" disabled={busy} onClick={() => void load(parts.after!, "after")}>Show more after it</Button> : null}
    </Sheet>
  )
}
