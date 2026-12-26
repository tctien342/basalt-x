/** What is done with a whole template: duplicate, delete, and who thinks by it. */
import { api } from "@/api/client"
import { Confirm } from "@/components/ui/overlay"
import { toast } from "@/components/ui/toast"
import { errorText } from "@/features/models/domain"
import { bodyOf, draftOf, freeName, type Row, type Template } from "./domain"
import { keepDraft, unsavedOf } from "./drafts"
import type { Put } from "./feed"

/** Saves it and gives what the lists show until they are read again. */
export async function saveTemplate(name: string, body: Omit<Template, "name">, was?: Row): Promise<Row> {
  const got = (await api.thinking.save(name, body)) as Partial<Row>
  return { used_by: was?.used_by ?? [], stats: was?.stats, updated: Date.now() / 1000, ...body, ...got, name }
}

export async function duplicate(t: Row, taken: readonly string[], put: Put): Promise<string | null> {
  const name = freeName(`${t.name.slice(0, 35)}-copy`, taken)
  try {
    put(name, await saveTemplate(name, { ...bodyOf(draftOf(t)), title: `${t.title || t.name}, copy` }))
    toast(`Made a copy of ${t.title || t.name}`)
    return name
  } catch (e) {
    toast(`Not duplicated: ${errorText(e)}`, { tone: "err" })
    return null
  }
}

/** Deletes one that no alias uses, with the way back. False: it is still there. */
export async function deleteAtOnce(t: Row, put: Put): Promise<boolean> {
  try { await api.thinking.remove(t.name) } catch (e) { toast(`Not deleted: ${errorText(e)}`, { tone: "err" }); return false }
  const draft = unsavedOf(t.name)
  put(t.name, null); keepDraft(t.name, null)
  toast(`Deleted ${t.title || t.name}`, { action: { label: "Undo", run: () => void saveTemplate(t.name, bodyOf(draftOf(t))).then((row) => { put(t.name, row); if (draft) keepDraft(t.name, { ...draft, of: row.updated }) }, (e) => toast(`Not brought back: ${errorText(e)}`, { tone: "err" })) } })
  return true
}

/** Gives an alias the template, or none. Its other defaults stay. */
export async function setTemplateOf(alias: { name: string; defaults?: Record<string, number | string> | null }, name: string | null) {
  const { thinking_template: _, ...rest } = alias.defaults ?? {}
  await api.lora.updateAlias(alias.name, { defaults: name ? { ...rest, thinking_template: name } : rest })
}

/** One that aliases use: they are named, and it is taken from them first. */
export function DeleteUsed({ template: t, put, onClose, gone }: { template: Row; put: Put; onClose(): void; gone?(): void }) {
  const n = t.used_by.length
  return (
    <Confirm open onOpenChange={(o) => { if (!o) onClose() }} title={`Delete ${t.title || t.name}?`} action={`Take it from ${n === 1 ? "it" : "them"} and delete`}
      description={`${t.used_by.join(", ")} ${n === 1 ? "thinks" : "think"} by this template. ${n === 1 ? "It then thinks" : "They then think"} without one again, from the next request on.`}
      onConfirm={async () => {
        const { aliases = [] } = await api.lora.aliases()
        for (const name of t.used_by) {
          const alias = aliases.find((a) => a.name === name)
          if (alias) await setTemplateOf(alias as Parameters<typeof setTemplateOf>[0], null)
        }
        if (!(await deleteAtOnce({ ...t, used_by: [] }, put))) throw new Error("It was taken from the aliases, but could not be deleted.")
        gone?.()
      }} />
  )
}
