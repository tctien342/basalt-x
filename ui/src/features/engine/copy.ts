import { toast } from "@/components/ui/toast"

/** Copy text and say so. The clipboard API needs HTTPS or localhost, so plain HTTP falls back to a hidden field. */
export async function copyText(text: string, done: string): Promise<void> {
  let ok = false
  try {
    if (navigator.clipboard && window.isSecureContext) { await navigator.clipboard.writeText(text); ok = true }
  } catch { /* try the field */ }
  if (!ok) {
    const field = document.createElement("textarea")
    field.value = text
    field.style.cssText = "position:fixed;opacity:0"
    ;(document.activeElement?.closest("[role=dialog]") ?? document.body).append(field)        // a dialog takes the focus back from what is outside it
    field.select()
    try { ok = document.execCommand("copy") } catch { ok = false }
    field.remove()
  }
  if (ok) toast(done)
  else toast("The browser did not allow copying.", { tone: "err" })
}

export const message = (e: unknown): string => (e instanceof Error ? e.message : String(e))
