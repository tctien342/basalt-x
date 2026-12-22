/**
 * Add adapter — the FormSheet carrying the vanilla #lr-add form (plan Task 6:
 * every form and drawer lives in a right Sheet). Required repo + id with the
 * vanilla patterns; optional commit/subfolder/GGUF/hidden-alias. Submitting
 * posts the trimmed body (addFormBody); the parent closes the sheet only when
 * the operation was accepted.
 */

import type { FormEvent } from "react"

import { Button } from "@/components/ui/button"
import { FormSheet } from "@/components/FormSheet"
import { Input } from "@/components/ui/input"
import { Label } from "@/components/ui/label"
import { t } from "@/lib/strings"

import { addFormBody, type AddAdapterBody } from "./domain"

const FORM_ID = "javis-lora-add-form"

export interface AddAdapterFormProps {
  open: boolean
  onOpenChange(open: boolean): void
  busy: boolean
  onSubmit(body: AddAdapterBody): Promise<boolean>
}

export function AddAdapterForm({ open, onOpenChange, busy, onSubmit }: AddAdapterFormProps) {
  const submit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault()
    const data = new FormData(event.currentTarget)
    const field = (name: string) => String(data.get(name) ?? "")
    const body = addFormBody({
      repo: field("repo"),
      id: field("id"),
      revision: field("revision"),
      subfolder: field("subfolder"),
      file: field("file"),
      alias: field("alias"),
    })
    if (await onSubmit(body)) onOpenChange(false)
  }

  return (
    <FormSheet
      open={open}
      onOpenChange={onOpenChange}
      title={t("lora.addTitle")}
      footer={
        <Button type="submit" form={FORM_ID} disabled={busy}>
          {t("lora.addGo")}
        </Button>
      }
    >
      <form id={FORM_ID} onSubmit={submit} className="grid gap-3 py-2">
        <div className="grid gap-1.5">
          <Label htmlFor="lora-f-repo">{t("lora.f.repo")}</Label>
          <Input id="lora-f-repo" name="repo" required placeholder={t("lora.f.repoPh")} autoComplete="off" />
        </div>
        <div className="grid gap-1.5">
          <Label htmlFor="lora-f-id">{t("lora.f.id")}</Label>
          <Input id="lora-f-id" name="id" required pattern="[A-Za-z0-9_-]+" placeholder={t("lora.f.idPh")} autoComplete="off" />
        </div>
        <div className="grid gap-1.5">
          <Label htmlFor="lora-f-revision">{t("lora.f.revision")}</Label>
          <Input id="lora-f-revision" name="revision" pattern="[0-9a-f]{40}" placeholder={t("lora.f.revisionPh")} autoComplete="off" />
        </div>
        <div className="grid gap-1.5">
          <Label htmlFor="lora-f-subfolder">{t("lora.f.subfolder")}</Label>
          <Input id="lora-f-subfolder" name="subfolder" autoComplete="off" />
        </div>
        <div className="grid gap-1.5">
          <Label htmlFor="lora-f-file">{t("lora.f.file")}</Label>
          <Input id="lora-f-file" name="file" placeholder={t("lora.f.filePh")} autoComplete="off" />
        </div>
        <div className="grid gap-1.5">
          <Label htmlFor="lora-f-alias">{t("lora.f.alias")}</Label>
          <Input id="lora-f-alias" name="alias" placeholder={t("lora.f.aliasPh")} autoComplete="off" />
        </div>
      </form>
    </FormSheet>
  )
}
