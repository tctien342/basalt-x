/** The lines of a .env file: NAME=value, with `export`, quotes and comments. `wrong`: the numbers of lines that are none. */
export function fromDotenv(text: string): { rows: { name: string; value: string; line: string }[]; wrong: string[] } {
  const rows = new Map<string, { name: string; value: string; line: string }>(), wrong: string[] = []
  text.split(/\r?\n/).forEach((line, i) => {
    if (!line.trim() || line.trim().startsWith("#")) return
    const m = /^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$/.exec(line)
    if (!m) return void wrong.push(`line ${i + 1}`)
    const quoted = /^(["'])(.*)\1(?:\s+#.*)?$/.exec(m[2])
    const value = quoted ? (quoted[1] === '"' ? quoted[2].replace(/\\([n"\\])/g, (_, c: string) => (c === "n" ? "\n" : c)) : quoted[2]) : m[2].replace(/(^|\s+)#.*$/, "")
    if (!value) return void wrong.push(`line ${i + 1} has no value`)
    rows.set(m[1], { name: m[1], value, line })
  })
  return { rows: [...rows.values()], wrong }
}
