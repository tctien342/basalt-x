import { api } from "@/api/client"
import { toast } from "@/components/ui/toast"

/** Copies on plain http too, where the clipboard API does not exist. */
export async function copy(text: string): Promise<void> {
  try {
    if (navigator.clipboard) await navigator.clipboard.writeText(text)
    else {
      const area = Object.assign(document.createElement("textarea"), { value: text })
      // on the whole screen only what is inside the shown part can be selected
      const seat = document.fullscreenElement ?? document.body
      seat.append(area)
      area.select()
      const ok = document.execCommand("copy")
      area.remove()
      if (!ok) throw new Error("refused")
    }
    toast("Copied")
  } catch {
    toast("The browser did not allow copying. Select the text and copy it by hand.", { tone: "err" })
  }
}

/** Bytes that go through this page into a file; a larger one the browser fetches from the storage itself, and shows how far it is. */
const HERE = 16 << 20

/** Hands a file to the user. `data`: its text, or its address (data:, blob:, or in the file storage). */
export function download(name: string, data: string, type = ""): void {
  if (/^https?:/.test(data) && !type) {
    // by way of our server: under its own name, which a link to another host cannot give, and also when the link has ended
    void api.tools.storedFile(data).then((r) => {
      if (Number(r.headers.get("Content-Length")) > HERE) { void r.body?.cancel(); throw new Error("large") }
      return r.blob()
    })
      .then((b) => { const at = URL.createObjectURL(b); download(name, at); setTimeout(() => URL.revokeObjectURL(at), 10_000) })
      .catch(() => { window.open(data, "_blank", "noopener") })
    return
  }
  const made = /^(?:data|blob):/.test(data) && !type ? "" : URL.createObjectURL(new Blob([data], { type }))
  const a = Object.assign(document.createElement("a"), { href: made || data, download: name })
  a.click()
  if (made) setTimeout(() => URL.revokeObjectURL(made), 10_000)
}
