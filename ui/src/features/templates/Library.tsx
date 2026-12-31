/** The templates: the original, which stays as it is, and those made here, each with its state and who uses it. */
import { useState } from "react"
import { Link } from "react-router"
import { IconCopyPlus, IconDots, IconDownload, IconPencil, IconTrash } from "@tabler/icons-react"
import { cn } from "cn"

import { Badge } from "@/components/ui/badge"
import { IconButton } from "@/components/ui/button"
import { ListSearch, NothingFound, useFind } from "@/components/ui/find"
import { Menu } from "@/components/ui/overlay"
import { Panel } from "@/components/ui/panel"
import { toast } from "@/components/ui/toast"
import { errorText } from "@/features/models/domain"
import { ago } from "@/lib/format"
import { useNow } from "@/lib/useNow"
import { DeleteTemplate, exportFile, RenameTemplate, sourceOf, type Start } from "./actions"
import { link, ORIGINAL, STATUS, type Row, type TemplatesData } from "./domain"
import { keepDraft, useDrafts } from "./drafts"
import type { Put } from "./feed"

/** `open`: the id that is shown beside it. */
export function Library({ data, open, put, begin, leave }: { data: TemplatesData; open?: string; put: Put; begin(start: Start): void; /** The open one was deleted. */ leave(): void }) {
  const drafts = useDrafts(), now = useNow(), [remove, setRemove] = useState<Row | null>(null), [rename, setRename] = useState<{ row: Row; source: string } | null>(null)
  const find = useFind("templates"), found = data.templates.filter((t) => find.hit([t.name, t.id, t.about, STATUS[t.status].word, ...t.used_by])), original = find.hit(["Original", ORIGINAL])
  const withSource = (id: string, then: (source: string) => void) => void sourceOf(id, data).then(then, (e) => toast(`Not read: ${errorText(e)}`, { tone: "err" }))
  const users = (id: string) => data.templates.find((t) => t.id === id)?.used_by ?? []
  const item = (id: string, name: string, more: React.ReactNode, items: Parameters<typeof Menu>[0]["items"]) => (
    <li key={id} className={cn("relative flex items-start gap-1 rounded-md py-2 pr-1 pl-3 transition-colors", id === open ? "bg-raised" : "hover:bg-hover")}>
      <div className="min-w-0 flex-1">
        <Link to={link(id)} aria-current={id === open ? "page" : undefined} className="rounded-sm font-medium [overflow-wrap:anywhere] after:absolute after:inset-0 after:content-['']">{name}</Link>
        <div className="mt-0.5 text-sm text-fg-3">{more}</div>
      </div>
      <Menu trigger={<IconButton label={`Actions for ${name}`} size="sm" className="relative"><IconDots /></IconButton>} items={items} />
    </li>
  )
  const copy = (id: string, name: string) => ({ label: "Make a copy", icon: <IconCopyPlus />, onSelect: () => begin({ from: id, name: id === ORIGINAL ? "" : `${name}, copy` }) }), save = (id: string) => ({ label: "Export as a file", icon: <IconDownload />, onSelect: () => withSource(id, (s) => exportFile(id, s)) })
  return (
    <Panel className="h-full min-h-0" title="Templates" note={data.family} bodyClassName="overflow-y-auto px-2 pb-2">
      {data.templates.length ? <ListSearch find={find} label="Search templates" shown={found.length + Number(original)} of={data.templates.length + 1} className="mx-1 mb-2 w-auto!" /> : null}
      {found.length || original ? null : <NothingFound find={find} what="template" className="px-2 py-6" />}
      <ul className="flex flex-col gap-0.5">
        {original && item(ORIGINAL, "Original", <>Read only, {data.original.lines} lines. For every alias that has no other.</>, [copy(ORIGINAL, "Original"), save(ORIGINAL)])}
        {found.map((t) => item(t.id, t.name, <>
          <span className="flex flex-wrap items-center gap-1.5"><Badge tone={STATUS[t.status].tone}>{STATUS[t.status].word}</Badge>{t.fits ? null : <Badge tone="warn">Another family</Badge>}{drafts[t.id] ? <Badge tone="warn">Unsaved</Badge> : null}<span className="num">{ago(t.updated, now)}</span></span>
          <span className="mt-0.5 block [overflow-wrap:anywhere]">{t.used_by.length ? `Used by ${users(t.id).join(", ")}` : "No alias uses it"}</span>
        </>, [copy(t.id, t.name), { label: "Rename", icon: <IconPencil />, onSelect: () => withSource(t.id, (source) => setRename({ row: t, source })) }, save(t.id), null, { label: "Delete template", icon: <IconTrash />, danger: true, onSelect: () => setRemove(t) }]))}
      </ul>
      {data.templates.length ? null : <p className="px-3 py-3 text-sm text-pretty text-fg-3">None of your own yet. Make a copy of the original and change that: the preview shows what the model then reads.</p>}
      {data.broken?.length ? <div className="mt-3 px-3 text-sm"><h3 className="font-medium text-warn">Files that cannot be read</h3><ul className="mt-1 text-fg-2">{data.broken.map((b) => <li key={b.id} className="[overflow-wrap:anywhere]"><span className="font-mono">{b.id}</span>: {b.error}</li>)}</ul></div> : null}
      {remove ? <DeleteTemplate row={remove} put={put} onClose={() => setRemove(null)} gone={() => { if (remove.id === open) leave() }} /> : null}
      {rename ? <RenameTemplate {...rename} put={put} onClose={() => setRename(null)} done={(now) => { const d = drafts[now.id]; if (d && d.rev === rename.row.rev) keepDraft(now.id, { ...d, rev: now.rev }) }} /> : null}
    </Panel>
  )
}
