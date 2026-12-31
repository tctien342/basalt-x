/** All templates as plates: what each leads through, for whom, and what its replies were like. */
import { useState } from "react"
import { Link, useNavigate } from "react-router"
import { IconBulb, IconCopyPlus, IconDots, IconPencil, IconTrash } from "@tabler/icons-react"

import { Badge } from "@/components/ui/badge"
import { Button, IconButton } from "@/components/ui/button"
import { ListSearch, NothingFound, useFind } from "@/components/ui/find"
import { Menu } from "@/components/ui/overlay"
import { Empty, Panel } from "@/components/ui/panel"
import { Sideways } from "@/components/ui/sideways"
import { Clamp } from "@/features/models/bits"
import { int } from "@/lib/format"
import { deleteAtOnce, DeleteUsed, duplicate } from "./actions"
import { PhaseBar, PhaseMark } from "./Bar"
import { sameDraft, draftOf, type Row, type ThinkData } from "./domain"
import { useDrafts } from "./drafts"
import { templateLink, type Put } from "./feed"
import { WhichOne } from "./WhichOne"

export const IDEA = "A template leads the thinking of a reply through a few headings, each with its share of a token budget. The model still thinks in its own words, and a heading only comes between two paragraphs."

export function Library({ data, put }: { data: ThinkData; put: Put }) {
  const drafts = useDrafts(), navigate = useNavigate(), [remove, setRemove] = useState<Row | null>(null), names = data.templates.map((t) => t.name)
  const find = useFind("thinking"), found = data.templates.filter((t) => find.hit([t.title, t.name, t.about, ...t.phases.map((p) => p.text), ...t.used_by]))
  const drop = (t: Row) => { if (t.used_by.length) setRemove(t); else void deleteAtOnce(t, put) }
  return (
    <>
      {data.broken?.length ? (
        <Panel title="Files that cannot be used" className="mb-4">
          <ul className="flex flex-col gap-1 text-sm">{data.broken.map((b) => <li key={b.file} className="text-warn [overflow-wrap:anywhere]"><span className="font-mono">{b.file}</span>: {b.why}</li>)}</ul>
          <p className="mt-2 text-sm text-fg-3">The last good version of each goes on working. Repair the file, or save the template here again.</p>
        </Panel>
      ) : null}
      {data.templates.length ? <>
        <p className="mb-4 max-w-3xl text-pretty text-fg-2">{IDEA}</p>
        <ListSearch find={find} label="Search thinking templates" shown={found.length} of={data.templates.length} className="mb-4" />
        {found.length ? null : <Panel><NothingFound find={find} what="template">Names, what they are for, their headings and the aliases that use them are searched.</NothingFound></Panel>}
        <ul className="grid gap-4 md:grid-cols-[repeat(auto-fill,minmax(21rem,1fr))]">
          {found.map((t) => {
            const mine = drafts[t.name], link = templateLink(t.name)
            return (
              <li key={t.name} className="flex min-w-0">
                <Panel className="w-full" bodyClassName="flex flex-col gap-3 pt-3" signal={t.updated}>
                  <div>
                    <div className="flex items-start gap-2">
                      <Link to={link} className="min-w-0 rounded-sm text-lg/6 font-semibold underline-offset-3 [overflow-wrap:anywhere] hover:underline">{t.title || t.name}</Link>
                      <span className="ml-auto flex shrink-0 items-center gap-1.5">
                        {mine && !sameDraft(mine.draft, draftOf(t)) ? <Badge tone="warn">Unsaved changes</Badge> : null}
                        <Menu trigger={<IconButton label={`Actions for ${t.title || t.name}`} size="sm"><IconDots /></IconButton>} items={[
                          { label: "Edit and try", icon: <IconPencil />, onSelect: () => void navigate(link) },
                          { label: "Duplicate", icon: <IconCopyPlus />, onSelect: () => void duplicate(t, names, put).then((name) => { if (name) void navigate(templateLink(name)) }) },
                          null, { label: "Delete template", icon: <IconTrash />, danger: true, onSelect: () => drop(t) }]} />
                      </span>
                    </div>
                    <p className="font-mono text-xs text-fg-3 [overflow-wrap:anywhere]">{t.name}</p>
                  </div>
                  {t.about ? <Clamp>{t.about}</Clamp> : null}
                  <div className="mt-auto">
                    <PhaseBar phases={t.phases} />
                    <ol className="mt-2.5 flex flex-col gap-1.5 text-sm text-fg-2">
                      {t.phases.map((p, i) => <li key={i} className="flex items-center gap-2"><PhaseMark i={i} /><span className="min-w-0 flex-1 truncate" title={p.text}>{p.text}</span><span className="num text-fg-3">{int(t.target_tokens * p.share)}</span></li>)}
                    </ol>
                  </div>
                  <div className="border-t border-line pt-2 text-sm text-fg-3">
                    <p className="num"><span className="text-fg">{int(t.target_tokens)}</span> tokens of thinking as the target{t.stats?.thinking_tokens_median ? <>, usually <span className="text-fg">{int(t.stats.thinking_tokens_median)}</span></> : null}</p>
                    <Users names={t.used_by} />
                  </div>
                </Panel>
              </li>
            )
          })}
        </ul>
        {data.templates.length > 1 ? <WhichOne rows={data.templates} /> : null}
      </> : <Panel><Empty icon={<IconBulb />} title="No templates yet" action={<Button onClick={() => void navigate("/thinking/new")}>New template</Button>}>{IDEA}</Empty></Panel>}
      {remove ? <DeleteUsed template={remove} put={put} onClose={() => setRemove(null)} /> : null}
    </>
  )
}

function Users({ names }: { names: string[] }) {
  if (!names.length) return <p className="mt-1 flex min-h-7 items-center">No alias uses it</p>
  return (
    <div className="mt-1 flex items-center gap-2"><span className="shrink-0">Used by</span>
      <Sideways className="flex-1" row="gap-1">
      {names.map((a) => <Link key={a} to={`/models/aliases/${encodeURIComponent(a)}`} className="inline-flex min-h-7 items-center rounded-sm bg-raised px-2 text-fg-2 [overflow-wrap:anywhere] hover:text-fg">{a}</Link>)}
      </Sideways>
    </div>
  )
}
