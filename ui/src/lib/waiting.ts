/** The line that the server writes into the thinking while the model writes a private call or its tools run (`Waiting` in serve/private_calls.py). It takes it out again before the model reads it. */
const LINE = /\n{0,2}⏳ ((?:Writing|Running) [^\n]*)(\n?)/g, TIME = /^\d+ (?:min|s)(?: \d+ s)?$/

/** The text without these lines, and what it waits for now: the line that has no end yet, without its dots. */
export function waitingOf(text: string): { rest: string; now: string | null } {
  if (!text.includes("⏳ ")) return { rest: text, now: null }
  let now: string | null = null
  const rest = text.replace(LINE, (all, said: string, end: string, at: number) => {
    if (!end && at + all.length === text.length) now = said.split(/ ·+(?: |$)/).map((x) => x.trim()).filter((x) => x && !TIME.test(x)).at(-1) ?? null
    return ""
  })
  return { rest, now }
}
