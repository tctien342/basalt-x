import { useState } from "react"
import { Link, useNavigate } from "react-router"
import { IconStack2 } from "@tabler/icons-react"
import { cn } from "cn"

import { Rows } from "@/components/motion"
import { Badge, Status } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { SearchInput } from "@/components/ui/fields"
import { Empty, Panel } from "@/components/ui/panel"
import { CopyButton } from "./bits"
import { groupAliases, matches, ownDisplay, shownWeight, splitName, weightText, type AliasRow, type AliasesData } from "./domain"

export function AliasList({ data }: { data: AliasesData }) {
  const [query, setQuery] = useState(""), [showOff, setShowOff] = useState(false)
  const found = data.aliases.filter((a) => matches(a, query)), { groups, off } = groupAliases(found)
  const offShown = showOff || query.trim() !== ""
  const sections = [...groups, ...(off.length && offShown ? [{ title: "Not served", rows: off }] : [])]
  return (
    <div className="flex flex-col gap-3">
      <SearchInput label="Search aliases, adapters and purposes" value={query} onChange={(e) => setQuery(e.target.value)} className="max-w-96" />
      {found.length === 0 ? (
        <Panel>
          {data.aliases.length === 0
            ? <Empty icon={<IconStack2 />} title="No aliases yet">An alias is a model name that adds adapters, instructions or skills to the base model.</Empty>
            : <Empty title={`No alias matches “${query.trim()}”`} action={<Button onClick={() => setQuery("")}>Clear search</Button>}>Names, purposes and adapter ids are searched.</Empty>}
        </Panel>
      ) : (
        <Panel bodyClassName="p-0 pt-0">
          <table className="w-full table-fixed text-left max-md:block">
            <thead className="text-sm text-fg-3 max-md:hidden">
              <tr>
                <th className="w-[34%] py-2.5 pr-3 pl-4 font-normal lg:w-[31%] xl:w-[27%]">Model</th>
                <th className="py-2.5 pr-3 font-normal">What it is for</th>
                <th className="w-[28%] py-2.5 pr-3 font-normal">Made of</th>
                <th className="w-28 py-2.5 pr-4 font-normal">Status</th>
              </tr>
            </thead>
            {sections.map((g) => (
              <Rows key={g.title} as="tbody" className="max-md:block">
                <tr className="border-t border-line first:max-md:border-t-0 max-md:block">
                  <th colSpan={4} scope="colgroup" className="bg-bg/60 px-4 py-1.5 text-sm font-medium text-fg-2 max-md:block">{g.title} <span className="num font-normal text-fg-3">{g.rows.length}</span></th>
                </tr>
                {g.rows.map((a) => <Row key={a.name} a={a} data={data} />)}
              </Rows>
            ))}
          </table>
          {off.length && !query.trim() ? (
            <div className="border-t border-line px-2 py-2">
              <Button variant="ghost" size="sm" aria-expanded={showOff} onClick={() => setShowOff(!showOff)}>{showOff ? "Hide planned and removed" : `Show ${off.length} planned or removed`}</Button>
            </div>
          ) : null}
        </Panel>
      )}
    </div>
  )
}

function Row({ a, data }: { a: AliasRow; data: AliasesData }) {
  const navigate = useNavigate(), to = `/models/aliases/${encodeURIComponent(a.name)}`
  const [stem, short] = splitName(a.name, data.base), display = ownDisplay(a, data.aliases, data.base), purpose = a.purpose || a.about
  return (
    <tr onClick={(e) => { if (!(e.target as Element).closest("a, button") && !getSelection()?.toString()) void navigate(to) }}
      className="cursor-pointer border-t transition-colors border-line align-top hover:bg-hover max-md:grid max-md:grid-cols-[minmax(0,1fr)_auto] max-md:gap-x-3 max-md:px-4 max-md:py-2.5">
      <td className="py-2 pr-3 pl-4 max-md:block max-md:p-0">
        <span className="flex items-start gap-1">
          <Link to={to} className="min-w-0 rounded-sm font-medium [overflow-wrap:anywhere]"><span className="font-normal text-fg-3">{stem}</span>{short}</Link>
          <CopyButton text={a.name} label="Copy model id" className="-my-1 opacity-60 hover:opacity-100" />
        </span>
        {display ? <span className="block text-sm text-fg-3">{display}</span> : null}
        {a.generated ? <Badge title={a.generated.why}>Auto generated</Badge> : null}
      </td>
      <td className="py-2 pr-3 text-sm text-fg-2 max-md:order-3 max-md:col-span-2 max-md:block max-md:p-0 max-md:pt-1"><span className="line-clamp-2" title={purpose}>{purpose || <span className="text-fg-3">–</span>}</span></td>
      <td className="py-2 pr-3 max-md:order-4 max-md:col-span-2 max-md:block max-md:p-0 max-md:pt-1.5"><MadeOf a={a} /></td>
      <td className="py-2 pr-4 text-sm max-md:block max-md:p-0 max-md:text-right"><AliasStatus a={a} /></td>
    </tr>
  )
}

function MadeOf({ a }: { a: AliasRow }) {
  const adds = [a.instructions ? "instructions" : "", a.skills.length ? `${a.skills.length} ${a.skills.length === 1 ? "skill" : "skills"}` : "", a.looped ? "looped" : ""].filter(Boolean)
  return (
    <span className="flex flex-wrap items-center gap-1">
      {a.adapters.map((id) => {
        const w = shownWeight(a, id)
        return <Badge key={id}>{id}{w !== undefined ? <span className="num text-fg">×{weightText(w)}</span> : null}</Badge>
      })}
      {a.adapters.length === 0 ? <span className="text-sm text-fg-3">No adapters</span> : null}
      {adds.length ? <span className={cn("text-sm text-fg-3", a.adapters.length && "ml-0.5")}>+ {adds.join(", ")}</span> : null}
    </span>
  )
}

export function AliasStatus({ a }: { a: AliasRow }) {
  if (a.status === "testing") return <Badge tone="warn" title="Served, but left out of the model list">Testing, hidden</Badge>
  if (a.status !== "live") return <Badge>{a.status.charAt(0).toUpperCase() + a.status.slice(1)}</Badge>
  return a.served ? <Status tone="ok">Live</Status> : <Badge tone="warn" title="The running engine does not serve it">Not loaded</Badge>
}
