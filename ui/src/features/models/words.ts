/** Where two texts differ, word by word: for each side its text in pieces, `same` where the other side has it too. */
export interface Piece { text: string; same: boolean }
const MOST = 4_000_000      // cells of the table: two texts of about 2,000 words

export function differences(a: string, b: string): [Piece[], Piece[]] {
  const x = a.match(/\s+|\w+|[^\s\w]+/gu) ?? [], y = b.match(/\s+|\w+|[^\s\w]+/gu) ?? []
  let head = 0, tail = 0
  while (head < x.length && head < y.length && x[head] === y[head]) head++
  while (tail < x.length - head && tail < y.length - head && x[x.length - 1 - tail] === y[y.length - 1 - tail]) tail++
  const n = x.length - head - tail, m = y.length - head - tail
  const inX = new Array<boolean>(x.length).fill(true), inY = new Array<boolean>(y.length).fill(true)
  for (let i = 0; i < n; i++) inX[head + i] = false
  for (let j = 0; j < m; j++) inY[head + j] = false
  if (n && m && n * m <= MOST) {
    // len[i][j]: the longest run of words, in order, that x from i and y from j have in common
    const w = m + 1, len = new Uint16Array((n + 1) * w)
    for (let i = n - 1; i >= 0; i--) for (let j = m - 1; j >= 0; j--)
      len[i * w + j] = x[head + i] === y[head + j] ? len[(i + 1) * w + j + 1] + 1 : Math.max(len[(i + 1) * w + j], len[i * w + j + 1])
    for (let i = 0, j = 0; i < n && j < m;) {
      if (x[head + i] === y[head + j]) { inX[head + i++] = true; inY[head + j++] = true }
      else if (len[(i + 1) * w + j] >= len[i * w + j + 1]) i++
      else j++
    }
  }
  return [pieces(x, inX), pieces(y, inY)]
}

function pieces(words: string[], same: boolean[]): Piece[] {
  const out: Piece[] = []
  words.forEach((text, i) => {
    const last = out.at(-1), is = same[i]
    if (last && last.same === is) last.text += text
    else out.push({ text, same: is })
  })
  return out
}
