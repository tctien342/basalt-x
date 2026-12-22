import { useState, type FormEvent } from "react"

import { Button } from "@/components/ui/button"
import { Field, Input } from "@/components/ui/fields"
import { getSessionKey, setSessionKey } from "@/lib/storage"
import { useEngine } from "./engine"

/** Covers the app while the engine asks for a key. The key stays in this browser tab's session. */
export function LockScreen() {
  const { status, reopen } = useEngine(), [value, setValue] = useState("")
  if (status !== "locked") return null
  const refused = getSessionKey() !== "" && !value
  const submit = (e: FormEvent) => { e.preventDefault(); if (value.trim()) { setSessionKey(value.trim()); setValue(""); reopen() } }
  return (
    <div role="dialog" aria-modal="true" aria-labelledby="lock-t" className="fixed inset-0 z-50 grid place-items-center bg-bg p-4">
      <form onSubmit={submit} className="flex w-full max-w-90 flex-col gap-4">
        <div><h1 id="lock-t" className="text-xl font-semibold">Enter the API key</h1><p className="mt-1 text-fg-3">This engine was started with <code className="font-mono text-sm">--api-key</code>.</p></div>
        <Field label="API key" error={refused ? "The engine did not accept that key." : undefined}>{(c) => <Input {...c} type="password" autoFocus autoComplete="current-password" value={value} onChange={(e) => setValue(e.target.value)} />}</Field>
        <Button type="submit" variant="primary" disabled={!value.trim()}>Unlock</Button>
      </form>
    </div>
  )
}
