import { useEffect, useState, type FormEvent } from "react"
import { Link, useNavigate } from "react-router"
import { IconBook2, IconCopyPlus, IconDots, IconDownload, IconPencil, IconPlus, IconTrash } from "@tabler/icons-react"
import { cn } from "cn"

import { api } from "@/api/client"
import { Badge } from "@/components/ui/badge"
import { Button, IconButton } from "@/components/ui/button"
import { Failure, failed, type Failed } from "@/components/ui/failure"
import { Field, Input } from "@/components/ui/fields"
import { ListSearch, NothingFound, useFind, useKept } from "@/components/ui/find"
import { Confirm, Menu, Sheet } from "@/components/ui/overlay"
import { Empty, ErrorNote, Panel, Skeleton } from "@/components/ui/panel"
import { Select } from "@/components/ui/select"
import { Sideways } from "@/components/ui/sideways"
import { toast } from "@/components/ui/toast"
import { bytes, int } from "@/lib/format"
import { Clamp, Markdown } from "./bits"
import { errorText, originOf, packs, pickNames, skillState, skillTexts, type Skill, type SkillChoice } from "./domain"
import { RUN_NAMES } from "./skillDraft"

interface Added { added?: Skill[]; skill?: Skill; choices?: SkillChoice[]; truncated?: boolean; total?: number }

/** Add from skills.sh or GitHub. A repository with several skills asks which ones. */
export function AddSkillSheet({ open, onOpenChange, onAdded }: { open: boolean; onOpenChange(open: boolean): void; onAdded(ids: string[]): void }) {
  const [source, setSource] = useState(""), [skill, setSkill] = useState(""), [busy, setBusy] = useState(false), [error, setError] = useState<Failed | null>(null)
  const [found, setFound] = useState<Added | null>(null), [checked, setChecked] = useState<number[]>([]), find = useFind("skills to add", false)

  const send = async (pick?: string[]) => {
    setBusy(true); setError(null)
    try {
      const got = (await api.skills.add({ source: source.trim(), ...(skill.trim() ? { skill: skill.trim() } : {}), ...(pick ? { pick } : {}) })) as Added
      if (got.choices) { find.set(""); setFound(got); setChecked(got.choices.map((_, i) => i)); return }
      const added = got.added ?? (got.skill ? [got.skill] : [])
      toast(`Added ${added.length} ${added.length === 1 ? "skill" : "skills"} to the library`)
      setSource(""); setSkill(""); setFound(null)
      onOpenChange(false)
      onAdded(added.map((s) => s.id))
    } catch (e) {
      setError(failed(e))
    } finally {
      setBusy(false)
    }
  }
  // The sheet may sit inside another form: React lets a submit bubble through the portal, which would save the alias too.
  const submit = (e: FormEvent) => { e.preventDefault(); e.stopPropagation(); if (found?.choices) void send(pickNames(found.choices, checked)); else void send() }
  const choices = found?.choices, rows = (choices ?? []).map((c, i) => ({ c, i })).filter(({ c }) => find.hit([c.name, c.path, c.description])), seen = rows.map((r) => r.i)

  return (
    <Sheet open={open} onOpenChange={(o) => { if (!busy) { setError(null); onOpenChange(o) } }} title="Add from skills.sh" description="Downloads the skill and pins it to the commit it has now."
      footer={<>
        <Button onClick={() => onOpenChange(false)} disabled={busy}>Cancel</Button>
        <Button variant="primary" type="submit" form="add-skill" disabled={busy || !source.trim() || (choices && !checked.length)}>
          {busy ? "Downloading…" : choices ? `Add ${checked.length} ${checked.length === 1 ? "skill" : "skills"}` : "Add skill"}
        </Button>
      </>}>
      <form id="add-skill" onSubmit={submit} className="flex flex-col gap-4">
        <Field label="Source" hint="A skills.sh address, a GitHub address or an npx skills add command.">
          {(c) => <Input {...c} autoFocus value={source} onChange={(e) => { setSource(e.target.value); setFound(null) }} />}
        </Field>
        <Field label="Skill name" hint="Only needed when the repository holds several and you want one of them.">
          {(c) => <Input {...c} value={skill} onChange={(e) => { setSkill(e.target.value); setFound(null) }} />}
        </Field>
        {error ? <ErrorNote><Failure {...error} /></ErrorNote> : null}
        {choices ? (
          <fieldset className="min-w-0">
            <legend className="mb-1 font-medium">{found.truncated ? `Showing ${choices.length} of ${int(found.total)} skills. Name one above to add it directly.` : `${choices.length} skills found. Choose which to add.`}</legend>
            {choices.length > 10 ? <ListSearch find={find} label="Search these skills" shown={rows.length} of={choices.length} className="my-2" /> : null}
            {rows.length ? <label className="flex items-center gap-2 py-1.5 text-sm"><input type="checkbox" className="size-4 accent-fg" checked={seen.every((i) => checked.includes(i))} onChange={(e) => setChecked(e.target.checked ? [...new Set([...checked, ...seen])].sort((a, b) => a - b) : checked.filter((i) => !seen.includes(i)))} />{find.on ? `Select these ${rows.length}` : "Select all"}</label>
              : <NothingFound find={find} what="skill" className="py-6" />}
            <ul className="divide-y divide-line border-t border-line">
              {rows.map(({ c, i }) => (
                <li key={`${c.path}-${c.name}`}>
                  <label className="flex items-start gap-2 py-2">
                    <input type="checkbox" className="mt-1 size-4 shrink-0 accent-fg" checked={checked.includes(i)} onChange={(e) => setChecked(e.target.checked ? [...checked, i] : checked.filter((x) => x !== i))} />
                    <span className="min-w-0 [overflow-wrap:anywhere]"><span className="font-medium">{c.name}</span> <span className="font-mono text-xs text-fg-3">{c.path || "."}</span><span className="block text-sm text-fg-3">{c.description}</span></span>
                  </label>
                </li>
              ))}
            </ul>
          </fieldset>
        ) : null}
      </form>
    </Sheet>
  )
}

export function SkillsView({ skills, onChange, adding, setAdding }: { skills: Skill[]; onChange(): void; adding: boolean; setAdding(v: boolean): void }) {
  const [busy, setBusy] = useState(""), [remove, setRemove] = useState<Skill | null>(null), [read, setRead] = useState<Skill | null>(null), navigate = useNavigate()
  const edit = (id: string) => void navigate(`/skills/${encodeURIComponent(id)}`)
  const copy = async (s: Skill) => {
    setBusy(s.id)
    const made = (got: { skill: Skill }) => { toast(`Copied as ${got.skill.name ?? got.skill.id}. Its scripts do not run until you choose where.`); onChange(); edit(got.skill.id) }
    const failed = (e: unknown) => toast(`Not copied: ${errorText(e)}`, { tone: "err" })
    try { made((await api.skills.copy(s.id)) as { skill: Skill }) } catch (e) { failed(e) }
    setBusy("")
  }
  const update = async (s: Skill, pack: boolean) => {
    setBusy(s.id)
    try {
      await api.skills.update(s.id, pack ? { pack: true } : {})
      toast(pack ? `Updated the skills of ${s.pack}` : `Updated ${s.name || s.id}`)
      onChange()
    } catch (e) {
      toast(`Update failed: ${errorText(e)}`, { tone: "err" })
    } finally {
      setBusy("")
    }
  }
  // one repository's skills stand together
  const find = useFind("skills"), [from, setFrom] = useKept("skills from"), [by, setBy] = useKept("skills by"), counts = new Map<string, number>()
  for (const s of skills) counts.set(originOf(s), (counts.get(originOf(s)) ?? 0) + 1)
  const aliases = [...new Set(skills.flatMap((s) => s.users ?? []))].sort(), repos = [...counts].filter(([k]) => k && k !== "own").sort(([a], [b]) => a.localeCompare(b))
  // what was picked may be gone by now: then it narrows nothing
  const origin = counts.has(from) ? from : "", user = by === "none" || aliases.some((a) => `@${a}` === by) ? by : ""
  const found = skills.filter((s) => find.hit(skillTexts(s)) && (!origin || originOf(s) === origin) && (!user || (user === "none" ? !s.users?.length : s.users?.includes(user.slice(1)))))
  const showAll = () => { find.set(""); setFrom(""); setBy("") }
  const sorted = packs(found).flatMap((p) => p.rows), used = sorted.filter((s) => s.users?.length)
  const groups = [{ title: "Used by aliases", rows: used }, { title: "In no alias yet", rows: sorted.filter((s) => !s.users?.length) }].filter((g) => g.rows.length)
  return (
    <>
      {skills.length === 0 ? (
        <Panel><Empty icon={<IconBook2 />} title="No skills in the library" action={<div className="flex flex-wrap justify-center gap-2"><Button onClick={() => edit("new")}><IconPencil />New skill</Button><Button onClick={() => setAdding(true)}><IconPlus />Add from skills.sh</Button></div>}>Skills are instructions an alias can load, with scripts if you like: write one or add one, then attach it on the alias.</Empty></Panel>
      ) : (
        <div className="flex flex-col gap-5">
          <div className="flex flex-wrap items-center gap-2">
            <ListSearch find={{ ...find, on: find.on || !!origin || !!user }} label="Search skills" shown={found.length} of={skills.length} className="sm:max-lg:max-w-none lg:w-96" />
            {counts.size > 1 ? <Select aria-label="Where from" className="min-w-0 max-sm:flex-1 sm:w-52" value={origin} onChange={setFrom} options={[{ value: "", title: "From anywhere" }, ...(counts.has("own") ? [{ value: "own", title: `Yours (${counts.get("own")})` }] : []), ...repos.map(([k, n]) => ({ value: k, title: `${k} (${n})` }))]} /> : null}
            {aliases.length ? <Select aria-label="Used by" className="min-w-0 max-sm:flex-1 sm:w-52" value={user} onChange={setBy} options={[{ value: "", title: "Used or not" }, { value: "none", title: "In no alias yet" }, ...aliases.map((a) => ({ value: `@${a}`, title: a }))]} /> : null}
          </div>
          {found.length ? null : <Panel><NothingFound find={find} what="skill" clear={origin || user ? showAll : undefined}>Names, descriptions, where they come from and the aliases that have them are searched.</NothingFound></Panel>}
          {groups.map((g) => (
            <section key={g.title} aria-label={g.title}>
              <h2 className="mb-2 text-sm font-medium text-fg-2">{g.title} <span className="num font-normal text-fg-3">{g.rows.length}</span></h2>
              <ul className="grid gap-4 md:grid-cols-[repeat(auto-fill,minmax(21rem,1fr))]">
                {g.rows.map((s) => {
                  const state = skillState(s), users = s.users ?? [], name = s.name || s.id, own = !!s.source?.own, open = () => (own ? edit(s.id) : setRead(s)), siblings = skills.filter((x) => s.pack && x.pack === s.pack)
                  return (
                    <li key={s.id} className="flex min-w-0">
                      <Panel className="w-full" bodyClassName="flex flex-col gap-2 pt-3" signal={s.source?.commit} light="var(--ok)">
                        <div>
                          <div className="flex items-start gap-2">
                            <button type="button" title={own ? "Edit" : "Read SKILL.md"} onClick={open} className="min-w-0 rounded-sm text-left text-lg/6 font-semibold underline-offset-3 [overflow-wrap:anywhere] hover:underline">{name}</button>
                            <span className="ml-auto flex shrink-0 items-center gap-1.5">
                              {s.update?.available ? <Button size="sm" disabled={!!busy} onClick={() => void update(s, false)}>{busy === s.id ? "Updating…" : "Update"}</Button> : null}
                              <Menu trigger={<IconButton label={`Actions for ${name}`} size="sm"><IconDots /></IconButton>} items={[
                                ...(own ? [{ label: "Edit", icon: <IconPencil />, onSelect: () => edit(s.id) }]
                                  : [{ label: "Read SKILL.md", icon: <IconBook2 />, onSelect: () => setRead(s) }, { label: "Copy as my own", icon: <IconCopyPlus />, disabled: !!busy, onSelect: () => void copy(s) }]),
                                ...(s.update?.available ? [{ label: "Update", icon: <IconDownload />, disabled: !!busy, onSelect: () => void update(s, false) }] : []),
                                ...(siblings.length > 1 && siblings.some((x) => x.update?.available) ? [{ label: `Update all ${siblings.length} of ${s.pack}`, icon: <IconDownload />, disabled: !!busy, onSelect: () => void update(s, true) }] : []),
                                null,
                                { label: "Remove skill", icon: <IconTrash />, danger: true, disabled: !!busy || users.length > 0, hint: users.length ? "In use" : undefined, onSelect: () => setRemove(s) },
                              ]} />
                            </span>
                          </div>
                          {own ? <p className="flex flex-wrap items-center gap-1.5 text-sm text-fg-3">Yours{s.run && s.run !== "none" ? <Badge tone={s.run === "sandbox" ? "neutral" : "warn"}>Runs: {RUN_NAMES[s.run]}</Badge> : null}</p>
                            : s.pack ? <p className="text-sm text-fg-3 [overflow-wrap:anywhere]">{s.pack}</p> : null}
                        </div>
                        {s.description ? <Clamp>{s.description}</Clamp> : null}
                        {s.update?.error ? <p className={cn("flex flex-wrap items-center gap-x-2 text-sm", s.update.limit ? "text-warn" : "text-err")}><Badge tone={state.tone}>{state.word}</Badge><span><Failure {...s.update} /></span></p> : null}
                        <div className="mt-auto pt-1"><Files skill={s} /></div>
                        {users.length ? <div className="flex items-center gap-2 border-t border-line pt-2 text-sm text-fg-3"><span className="shrink-0">Used by</span><Sideways className="flex-1" row="gap-1">{users.map((u) => <Link key={u} to={`/models/aliases/${encodeURIComponent(u)}`} className="inline-flex min-h-7 items-center rounded-sm bg-raised px-2 text-fg-2 [overflow-wrap:anywhere] hover:text-fg">{u}</Link>)}</Sideways></div> : null}
                      </Panel>
                    </li>
                  )
                })}
              </ul>
            </section>
          ))}
        </div>
      )}
      <AddSkillSheet open={adding} onOpenChange={setAdding} onAdded={onChange} />
      {read ? <ReadSheet skill={read} onClose={() => setRead(null)} /> : null}
      {remove ? <Confirm open onOpenChange={(o) => { if (!o) setRemove(null) }} title={`Remove ${remove.name || remove.id}?`} description={remove.source?.own ? "Its files are deleted for good." : "Its stored files are deleted. You can add it again from the same source."} action="Remove skill"
        onConfirm={async () => { await api.skills.remove(remove.id); toast(`Removed ${remove.name || remove.id}`); onChange() }} /> : null}
    </>
  )
}

/** What the skill brings: a block a file, as wide as the file is long. The bright one is SKILL.md, which the model reads first. */
function Files({ skill: s }: { skill: Skill }) {
  const files = [...(s.files ?? [])].sort((a, b) => Number(b.path === "SKILL.md") - Number(a.path === "SKILL.md") || b.size - a.size), most = 24, commit = s.source?.commit?.slice(0, 8)
  return (
    <div className="num text-sm text-fg-3" title={commit ? `Commit ${commit}` : undefined}>
      <div aria-hidden="true" className="mb-1.5 flex h-2 gap-0.5">
        {files.slice(0, most).map((f) => <i key={f.path} title={`${f.path}, ${bytes(f.size)}`} className={cn("grow-in min-w-1", f.path === "SKILL.md" ? "bg-fg" : "bg-line-strong")} style={{ flex: `${Math.max(1, f.size)} 1 0` }} />)}
      </div>
      SKILL.md {s.tokens ? `${int(s.tokens)} tokens` : (s.skill_md_bytes ?? 0) < 1024 ? "under 1 KiB" : bytes(s.skill_md_bytes)}{files.length > 1 ? `, ${files.length} files with ${bytes(s.bytes)} in all` : ""}{s.sub_skills?.length ? `, ${s.sub_skills.length} sub-skills` : ""}
    </div>
  )
}

function ReadSheet({ skill, onClose }: { skill: Skill; onClose(): void }) {
  const [body, setBody] = useState<{ text?: string; notice?: string; error?: string } | null>(null)
  const id = skill.id
  useEffect(() => {
    let gone = false
    api.skills.get(id).then(
      (got) => { const d = got as { skill_md?: string; notice?: string }; if (!gone) setBody({ text: d.skill_md ?? "", notice: d.notice }) },
      (e) => { if (!gone) setBody({ error: errorText(e) }) },
    )
    return () => { gone = true }
  }, [id])
  return (
    <Sheet open onOpenChange={(o) => { if (!o) onClose() }} title={skill.name || skill.id} size="medium"
      description={skill.source?.url ? <a href={skill.source.url} target="_blank" rel="noopener noreferrer" className="underline underline-offset-3 [overflow-wrap:anywhere]">{skill.source.url}</a> : undefined}>
      {!body ? <Skeleton className="h-60" /> : body.error ? <ErrorNote>Could not read SKILL.md: {body.error}</ErrorNote> : (
        <>
          {body.notice ? <p className="mb-3 text-sm text-warn">{body.notice}</p> : null}
          {body.text ? <Markdown text={body.text} /> : <p className="text-fg-3">The stored SKILL.md is empty or missing. Remove the skill and add it again.</p>}
        </>
      )}
    </Sheet>
  )
}
