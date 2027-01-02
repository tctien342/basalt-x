// Files that go with a question. They are kept in the conversation itself as data: addresses, and the engine's server reads them (serve/api/documents.py: PDF, Word,
// Excel, PowerPoint, text; pictures by the model). Pictures are made smaller here first: the model does not see more, and the conversation is saved whole each time.
export interface Attachment { name: string; type: string; /** Bytes. */ size: number; /** data: address; "" when it is not kept any more. */ url: string; /** It is on its way: the chat was opened just now. */ later?: true; fix?: Fix; /** A file of the chat's /tmp that the user wants changed (edit.ts): the question names it as @file. */ edit?: { path: string } }
/** A file of the chat's /tmp on the server that the model is asked to mend (fix.ts). */
export interface Fix { path: string; kind: string; why: string }

export const FILES_MAX = 20
export const DOC_MAX = 12 << 20
const TEXT_MAX = 3 << 20, SIDE = 2048, PLAIN = 1_200_000
/** Characters of all files in one conversation: the server keeps up to 32 MiB of it. */
export const CHAT_MAX = 24_000_000
/** Characters of the files that these messages hold. */
export const heldBy = (all: { files?: Attachment[] }[]): number => all.flatMap((m) => m.files ?? []).reduce((n, x) => n + x.url.length, 0)

const DOCS: Record<string, string> = {
  pdf: "application/pdf",
  docx: "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
  pptx: "application/vnd.openxmlformats-officedocument.presentationml.presentation",
  xlsx: "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
}
export const extOf = (name: string): string => /\.([a-z0-9_]+)$/i.exec(name)?.[1].toLowerCase() ?? ""
export const isPicture = (a: { type: string }): boolean => a.type.startsWith("image/")
export const isText = (a: { type: string }): boolean => a.type === "text/plain"
const mib = (n: number) => `${Math.round(n / (1 << 20))} MB`

export const address = (blob: Blob) => new Promise<string>((resolve, reject) => {
  const r = new FileReader()
  r.onload = () => resolve(String(r.result))
  r.onerror = () => reject(new Error("it could not be read"))
  r.readAsDataURL(blob)
})

async function picture(file: File): Promise<Attachment> {
  const map = await createImageBitmap(file).catch(() => { throw new Error("this browser cannot open that kind of picture. Save it as PNG or JPEG") })
  const by = Math.min(1, SIDE / Math.max(map.width, map.height))
  let blob: Blob = file
  if (by < 1 || file.size > PLAIN || !/^image\/(?:png|jpeg|webp)$/.test(file.type)) {
    const canvas = Object.assign(document.createElement("canvas"), { width: Math.max(1, Math.round(map.width * by)), height: Math.max(1, Math.round(map.height * by)) })
    canvas.getContext("2d")!.drawImage(map, 0, 0, canvas.width, canvas.height)
    const as = (type: string) => new Promise<Blob | null>((r) => canvas.toBlob(r, type, 0.9))
    let small = await as("image/webp")
    if (small?.type !== "image/webp") small = await as("image/jpeg")          // Safari writes no WebP
    if (!small) throw new Error("it could not be read")
    blob = small
  }
  map.close()
  return { name: file.name || "Picture", type: blob.type, size: blob.size, url: await address(blob) }
}

/** The text of a file, whatever it is called; null when it is none. */
export function decode(bytes: Uint8Array): string | null {
  const mark = (bytes[0] << 8) | bytes[1]
  if (mark === 0xfffe || mark === 0xfeff) return new TextDecoder(mark === 0xfffe ? "utf-16le" : "utf-16be").decode(bytes)
  if (bytes.subarray(0, 8192).includes(0)) return null
  try { return new TextDecoder("utf-8", { fatal: true }).decode(bytes) } catch { return new TextDecoder("windows-1252").decode(bytes) }
}

/** A file as it goes with a question. Throws why it cannot. */
export async function readFile(file: File): Promise<Attachment> {
  if (file.type.startsWith("image/") && file.type !== "image/svg+xml") return picture(file)
  const type = DOCS[extOf(file.name)]
  if (type) {
    if (file.size > DOC_MAX) throw new Error(`it is larger than ${mib(DOC_MAX)}`)
    return { name: file.name, type, size: file.size, url: await address(new Blob([await file.arrayBuffer()], { type })) }
  }
  if (file.size > TEXT_MAX) throw new Error(`it is larger than ${mib(TEXT_MAX)}`)
  if (!file.size) throw new Error("it is empty")
  const text = decode(new Uint8Array(await file.arrayBuffer()))
  if (text === null) throw new Error("only pictures, PDF, Word, Excel, PowerPoint and text files can be read")
  return { name: file.name || "Text", type: "text/plain", size: file.size, url: await address(new Blob([text], { type: "text/plain" })) }
}

/** The text of a kept text file. */
export const textOf = (a: Attachment): string => new TextDecoder().decode(Uint8Array.from(atob(a.url.slice(a.url.indexOf(",") + 1)), (c) => c.charCodeAt(0)))

/** Where in the chat's /tmp it lies, for a file that is not read with the question. */
export const asideOf = (a: Attachment): string | undefined => a.fix?.path ?? a.edit?.path

/** As the engine takes it. */
export const partOf = (a: Attachment): object =>
  asideOf(a) ? { type: "file", file: { filename: asideOf(a), file_data: a.url, in_prompt: false } }        // its text stands in the reply already, or the model opens it there
  : !a.url ? { type: "text", text: `[The file ${a.name} is not kept any more.]\n` }
  : isPicture(a) ? { type: "image_url", image_url: { url: a.url }, filename: a.name }
  : { type: "file", file: { filename: a.name, file_data: a.url } }

/** What the model is told of a file to mend. The same in every request, or the engine reads the chat again. */
export const fixWords = ({ path, kind, why }: Fix): string =>
  `[${path} holds the ${kind} you gave the user. ${kind === "page" ? "When it runs it reports an error" : "It cannot be drawn"}: ${why}\n` +
  "Change only what is wrong in that file with internal_edit, then give it to the user with internal_send_file. Do not write it out again. If you have no internal_ tools in this reply, send it again, corrected.]"

/** What the model is told of a file that the user wants changed; the same in every request, too. */
export const editWords = (path: string): string =>
  `[@${path.split("/").at(-1)} is the file ${path} in your working folder; you gave it to the user, who wants it changed. Change only what they ask for, in that file: look at it with internal_read, then use internal_edit. ` +
  "One that is no text (PDF, Word, Excel, PowerPoint, a picture) you change with internal_bash: what it was made from, if that is still in the folder, else the file itself. " +
  "Then give it to the user with internal_send_file, under the same path. Do not write all of it out again. If you have no internal_ tools in this reply, send the whole file, changed, in a block of code.]"

export const sizeWords = (n: number): string => (n < 1000 ? `${n} B` : n < 1e6 ? `${Math.round(n / 1000)} KB` : n < 1e9 ? `${(n / 1e6).toFixed(n < 1e8 ? 1 : 0)} MB` : `${(n / 1e9).toFixed(1)} GB`)
