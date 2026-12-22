/**
 * NoteEditor — the in-place note form (vanilla renderEditor): title (≤80),
 * category with a datalist of the store's categories, kind select, the text
 * textarea (≤1000) with its counter, Save / Cancel. The controller drives it
 * through the imperative handle (Ctrl/Cmd+Enter → save, `e`/`n` → focus) and
 * every input marks the form dirty (the unsaved-changes gate).
 */
import { forwardRef, useId, useImperativeHandle, useState } from "react"

import type { NoteDetail } from "@/api/types"
import { t } from "@/lib/strings"

import { ActionButton } from "./NoteView"
import { KINDS, TEXT_MAX, type NoteFields } from "./notesModel"

export interface NoteEditorHandle {
  save(): void
  focus(): void
}

export interface NoteEditorProps {
  /** The note being edited; null writes a new one. */
  note: NoteDetail | null
  cats: string[]
  defaults: { category: string; kind: string }
  msg: { text: string; bad?: boolean } | null
  onSave(f: NoteFields): void
  onCancel(): void
  onDirty(): void
}

export const NoteEditor = forwardRef<NoteEditorHandle, NoteEditorProps>(function NoteEditor(
  { note, cats, defaults, msg, onSave, onCancel, onDirty },
  ref,
) {
  const [title, setTitle] = useState(note?.title ?? "")
  const [category, setCategory] = useState(note?.category ?? defaults.category)
  const [kind, setKind] = useState(note?.kind ?? defaults.kind)
  const [text, setText] = useState(note?.text ?? "")
  const titleRef = useId()
  const catRef = useId()
  const kindRef = useId()
  const textRef = useId()
  const listId = useId()

  const read = (): NoteFields => ({
    title: title.trim(),
    text,
    category: category.trim(),
    kind,
  })

  useImperativeHandle(ref, () => ({
    save: () => onSave(read()),
    focus: () => document.getElementById(titleRef)?.focus?.(),
  }))

  const touch = () => onDirty()

  return (
    <div className="flex max-w-[72ch] flex-col gap-3">
      <h2 className="text-[15px] font-semibold text-fg">{note ? t("notes.editNote") : t("notes.newNoteTitle")}</h2>

      <Field label={t("notes.fieldTitle")} htmlFor={titleRef}>
        <input
          id={titleRef}
          value={title}
          maxLength={80}
          onChange={(e) => {
            setTitle(e.target.value)
            touch()
          }}
          className="h-8 w-full rounded-lg border border-input bg-transparent px-2.5 text-sm text-fg"
        />
      </Field>

      <div className="grid max-w-[72ch] grid-cols-2 gap-3 max-sm:grid-cols-1">
        <Field label={t("notes.fieldCategory")} htmlFor={catRef}>
          <input
            id={catRef}
            list={listId}
            value={category}
            onChange={(e) => {
              setCategory(e.target.value)
              touch()
            }}
            className="h-8 w-full rounded-lg border border-input bg-transparent px-2.5 text-sm text-fg"
          />
          <datalist id={listId}>
            {cats.map((c) => (
              <option key={c} value={c} />
            ))}
          </datalist>
        </Field>
        <Field label={t("notes.fieldKind")} htmlFor={kindRef}>
          <select
            id={kindRef}
            value={kind}
            onChange={(e) => {
              setKind(e.target.value)
              touch()
            }}
            className="h-8 w-full rounded-lg border border-input bg-transparent px-2 text-sm text-fg"
          >
            {KINDS.map((k) => (
              <option key={k} value={k}>
                {k}
              </option>
            ))}
          </select>
        </Field>
      </div>

      <Field label={t("notes.fieldText")} htmlFor={textRef}>
        <textarea
          id={textRef}
          value={text}
          maxLength={TEXT_MAX}
          rows={9}
          onChange={(e) => {
            setText(e.target.value)
            touch()
          }}
          className="min-h-[180px] w-full resize-y rounded-lg border border-input bg-transparent px-2.5 py-2 text-sm leading-relaxed text-fg"
        />
        <span className="tnum self-end font-mono text-[11px] text-fg-3">
          {t("notes.textCount", { n: text.length, max: TEXT_MAX })}
        </span>
      </Field>

      <div className="flex items-center gap-2">
        <ActionButton variant="primary" onClick={() => onSave(read())}>
          {t("notes.save")}
        </ActionButton>
        <ActionButton variant="ghost" onClick={onCancel}>
          {t("ui.cancel")}
        </ActionButton>
      </div>

      {msg && (
        <p className={msg.bad ? "font-mono text-xs break-words text-err" : "font-mono text-xs break-words text-fg-2"}>
          {msg.text}
        </p>
      )}
    </div>
  )
})

function Field({ label, htmlFor, children }: { label: string; htmlFor: string; children: React.ReactNode }) {
  return (
    <label htmlFor={htmlFor} className="flex min-w-0 max-w-[72ch] flex-col gap-1">
      <span className="text-[11px] font-medium text-fg-3">{label}</span>
      {children}
    </label>
  )
}