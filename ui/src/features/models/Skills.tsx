import { useEffect, useState, type FormEvent } from "react"
import { Link } from "react-router"
import { IconBook2, IconDots, IconDownload, IconPlus, IconTrash } from "@tabler/icons-react"
import { cn } from "cn"

import { api } from "@/api/client"
import { Rows } from "@/components/motion"
import { Badge } from "@/components/ui/badge"
import { Button, IconButton } from "@/components/ui/button"
import { Failure, failed, type Failed } from "@/components/ui/failure"
import { Field, Input } from "@/components/ui/fields"
import { Confirm, Menu, Sheet } from "@/components/ui/overlay"
import { Empty, ErrorNote, Panel, Skeleton } from "@/components/ui/panel"
import { toast } from "@/components/ui/toast"
import { bytes, int } from "@/lib/format"
import { Clamp, Markdown } from "./bits"
import { errorText, packs, pickNames, skillState, type Skill, type SkillChoice } from "./domain"

interface Added { added?: Skill[]; skill?: Skill; choices?: SkillChoice[]; truncated?: boolean; total?: number }

/** Add from skills.sh or GitHub. A repository with several skills asks which ones. */
export function AddSkillSheet({ open, onOpenChange, onAdded }: { open: boolean; onOpenChange(open: boolean): void; onAdded(ids: string[]): void }) {
  const [source, setSource] = useState(""), [skill, setSkill] = useState(""), [busy, setBusy] = useState(false), [error, setError] = useState<Failed | null>(null)
  const [found, setFound] = useState<Added | null>(null), [checked, setChecked] = useState<number[]>([])

  const send = async (pick?: string[]) => {
    setBusy(true); setError(null)
    try {
      const got = (await api.skills.add({ source: source.trim(), ...(skill.trim() ? { skill: skill.trim() } : {}), ...(pick ? { pick } : {}) })) as Added
      if (got.choices) { setFound(got); setChecked(got.choices.map((_, i) => i)); return }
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
  const choices = found?.choices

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
            <label className="flex items-center gap-2 py-1.5 text-sm"><input type="checkbox" className="size-4 accent-fg" checked={checked.length === choices.length} onChange={(e) => setChecked(e.target.checked ? choices.map((_, i) => i) : [])} />Select all</label>
            <ul className="divide-y divide-line border-t border-line">
              {choices.map((c, i) => (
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
  const [busy, setBusy] = useState(""), [remove, setRemove] = useState<Skill | null>(null), [read, setRead] = useState<Skill | null>(null)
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
  return (
    <>
      {skills.length === 0 ? (
        <Panel><Empty icon={<IconBook2 />} title="No skills in the library" action={<Button onClick={() => setAdding(true)}><IconPlus />Add from skills.sh</Button>}>Skills are instructions an alias can load: add one, then attach it on the alias.</Empty></Panel>
      ) : (
        <Panel bodyClassName="p-0 pt-0">
          {packs(skills).map(({ pack, rows }) => {
            const stale = rows.find((s) => s.update?.available), several = rows.length > 1
            return (
              <section key={pack} aria-label={pack || "Single skills"} className="border-line not-first:border-t">
                {several ? (
                  <header className="flex min-h-11 flex-wrap items-center gap-x-3 px-4 pt-2">
                    <h2 className="font-medium [overflow-wrap:anywhere]">{pack || "Single skills"}</h2><span className="num text-sm text-fg-3">{rows.length} skills</span>
                    {stale ? <Button size="sm" className="ml-auto" disabled={!!busy} onClick={() => void update(stale, true)}>Update pack</Button> : null}
                  </header>
                ) : null}
                <Rows className={several ? "ml-4 border-l border-line" : undefined}>
                  {rows.map((s) => {
                    const state = skillState(s), users = s.users ?? [], commit = s.source?.commit?.slice(0, 8), subs = s.sub_skills?.length, name = s.name || s.id
                    return (
                      <li key={s.id} className="relative grid gap-x-6 gap-y-1 px-4 py-3 transition-colors hover:bg-hover max-lg:pr-12 lg:grid-cols-[minmax(0,1fr)_15rem_7.5rem]">
                        <div className="min-w-0">
                          <p className="flex flex-wrap items-center gap-x-2 gap-y-1">
                            <button type="button" title="Read SKILL.md" onClick={() => setRead(s)} className="rounded-sm text-left font-medium underline-offset-3 [overflow-wrap:anywhere] hover:underline">{name}</button>
                            {state.tone === "neutral" ? null : <Badge tone={state.tone}>{state.word}</Badge>}
                            {several || !pack ? null : <span className="text-sm text-fg-3 [overflow-wrap:anywhere]">{pack}</span>}
                          </p>
                          {s.description ? <Clamp>{s.description}</Clamp> : null}
                          {s.update?.error ? <p className={cn("text-sm", s.update.limit ? "text-warn" : "text-err")}><Failure {...s.update} /></p> : null}
                        </div>
                        <div className="text-sm text-fg-3">
                          <p>{users.length ? <>Used by {users.map((u, i) => <span key={u}>{i ? ", " : ""}<Link to={`/models/aliases/${encodeURIComponent(u)}`} className="rounded-sm text-fg-2 underline-offset-3 hover:text-fg hover:underline">{u}</Link></span>)}</> : "Not used by any alias"}</p>
                          <p className="num" title={`SKILL.md ${bytes(s.skill_md_bytes)}${commit ? `, commit ${commit}` : ""}`}>{[`${s.files?.length ?? 0} ${s.files?.length === 1 ? "file" : "files"}, ${bytes(s.bytes)}`, subs ? `${subs} sub-skills` : ""].filter(Boolean).join(", ")}</p>
                        </div>
                        <div className="flex items-start justify-end gap-1.5 max-lg:absolute max-lg:top-2 max-lg:right-2">
                          {s.update?.available ? <Button size="sm" className="max-lg:hidden" disabled={!!busy} onClick={() => void update(s, false)}>{busy === s.id ? "Updating…" : "Update"}</Button> : null}
                          <Menu trigger={<IconButton label={`Actions for ${name}`} size="sm"><IconDots /></IconButton>} items={[
                            { label: "Read SKILL.md", icon: <IconBook2 />, onSelect: () => setRead(s) },
                            ...(s.update?.available ? [{ label: "Update", icon: <IconDownload />, disabled: !!busy, onSelect: () => void update(s, false) }] : []),
                            null,
                            { label: "Remove skill", icon: <IconTrash />, danger: true, disabled: !!busy || users.length > 0, hint: users.length ? "In use" : undefined, onSelect: () => setRemove(s) },
                          ]} />
                        </div>
                      </li>
                    )
                  })}
                </Rows>
              </section>
            )
          })}
        </Panel>
      )}
      <AddSkillSheet open={adding} onOpenChange={setAdding} onAdded={onChange} />
      {read ? <ReadSheet skill={read} onClose={() => setRead(null)} /> : null}
      {remove ? <Confirm open onOpenChange={(o) => { if (!o) setRemove(null) }} title={`Remove ${remove.name || remove.id}?`} description="Its stored files are deleted. You can add it again from the same source." action="Remove skill"
        onConfirm={async () => { await api.skills.remove(remove.id); toast(`Removed ${remove.name || remove.id}`); onChange() }} /> : null}
    </>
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
    <Sheet open onOpenChange={(o) => { if (!o) onClose() }} title={skill.name || skill.id} className="max-w-180"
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
