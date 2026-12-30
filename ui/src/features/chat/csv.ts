// The rows of a CSV file, to look at.
export const SHOWN_ROWS = 500
const COLUMNS = 50

/** `by`: what stands between two values; without it the one that the first line has most of. */
export function csvRows(text: string, by?: string): { rows: string[][]; more: boolean } {
  const line = /^[^\r\n]*/.exec(text)![0], cut = by ?? [",", ";", "\t"].map((c) => [line.split(c).length, c] as const).reduce((a, b) => (b[0] > a[0] ? b : a))[1]
  const rows: string[][] = []
  let row: string[] = [], value = "", quoted = false, i = 0
  const end = () => { row.push(value); value = ""; if (row.some((v) => v)) rows.push(row.slice(0, COLUMNS)); row = [] }
  for (; i < text.length && rows.length <= SHOWN_ROWS; i++) {
    const c = text[i]
    if (quoted) { if (c !== '"') value += c; else if (text[i + 1] === '"') { value += c; i++ } else quoted = false }
    else if (c === '"' && !value) quoted = true
    else if (c === cut) { row.push(value); value = "" }
    else if (c === "\n") end()
    else if (c !== "\r") value += c
  }
  if (value || row.length) end()
  return { rows: rows.slice(0, SHOWN_ROWS + 1), more: rows.length > SHOWN_ROWS + 1 || i < text.length }
}
