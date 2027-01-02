/** Which avatar a model name has. No React: `components/avatar.tsx` draws it. */

/** The examples of open-bot-avatar by their ids, said here too so that the package loads only where one is drawn. A new one goes to the end. */
export const SHAPES = ["controller", "barbell", "mug", "lightbulb", "chat", "sprout", "watering-can"]
/** The body's colours: light enough for the dark theme and its dark eyes, dark enough for the light one. The package wants hex. */
export const COLOURS: Record<string, string> = {
  red: "#e5534b", orange: "#ee8434", yellow: "#d8a712", lime: "#8db42c", green: "#3fa65c", teal: "#1fa99b",
  sky: "#38a1de", blue: "#5179ea", violet: "#9068e4", pink: "#dc5db4", sand: "#b18f67", slate: "#7f8b9e",
}
const HUES = Object.keys(COLOURS), ALL = SHAPES.length * HUES.length

/** "mug/teal": how an alias keeps the one that was picked for it (`avatar`), and how the page names every one. */
export type Look = string
/** `avatar`: the one that was picked. One that this page does not know counts as none. */
export interface Named { name: string; avatar?: string | null }

/** 7 shapes and 12 colours have no common divisor: every number is another look, and the next one differs in both. */
const lookAt = (n: number): Look => `${SHAPES[n % SHAPES.length]}/${HUES[n % HUES.length]}`
export const partsOf = (look: Look): [shape: string, colour: string] => look.split("/") as [string, string]
const known = (look: string | null | undefined): look is Look => {
  const [shape, colour] = partsOf(look ?? "")
  return SHAPES.includes(shape) && Object.hasOwn(COLOURS, colour) && look === `${shape}/${colour}`
}

export function hash(text: string): number {
  let h = 0x811c9dc5
  for (const c of new TextEncoder().encode(text)) h = Math.imul(h ^ c, 0x01000193)
  h = Math.imul(h ^ (h >>> 16), 0x45d9f3b)
  return (h ^ (h >>> 16)) >>> 0
}

/** `name:looped` is the same alias run in another way. */
const plain = (name: string) => name.replace(/:looped$/, "")

function assign(rows: readonly Named[]): { looks: Map<string, Look>; taken: Set<Look> } {
  const looks = new Map<string, Look>(), taken = new Set(rows.map((r) => r.avatar).filter(known))
  for (const { name, avatar } of rows) {
    const own = plain(name)
    if (looks.has(own)) continue
    let at = hash(own) % ALL
    for (let i = 0; i < ALL && taken.has(lookAt(at)); i++) at = (at + 1) % ALL
    // kept for the name although another one was picked for it, so that a pick moves nobody else
    taken.add(lookAt(at))
    looks.set(own, known(avatar) ? avatar : lookAt(at))
  }
  return { looks, taken }
}

/**
 * The look of every name of a list. It follows from the name alone, unless an earlier row has it already: then the next free one. So the
 * rows stand in the same order on every page, new ones last.
 */
export const looksOf = (rows: readonly Named[]): Map<string, Look> => assign(rows).looks
export const lookOf = (looks: Map<string, Look>, name: string): Look | undefined => looks.get(plain(name))

/** `looks` with the `names` that it lacks, such as the aliases of a model that does not run now: each has the one that follows from its name, or the next one that none of `names` has. */
export function looksWith(looks: Map<string, Look>, names: readonly string[]): Map<string, Look> {
  const all = new Map(looks), taken = new Set(names.map((n) => lookOf(looks, n)))
  for (const own of names.map(plain)) {
    if (all.has(own)) continue
    let at = hash(own) % ALL
    for (let i = 0; i < ALL && taken.has(lookAt(at)); i++) at = (at + 1) % ALL
    taken.add(lookAt(at))
    all.set(own, lookAt(at))
  }
  return all
}

/** One at random that nobody in the list has. */
export function anotherLook(rows: readonly Named[]): Look {
  const { taken } = assign(rows), all = Array.from({ length: ALL }, (_, i) => lookAt(i)), free = all.filter((l) => !taken.has(l)), from = free.length ? free : all
  return from[Math.floor(Math.random() * from.length)]
}
