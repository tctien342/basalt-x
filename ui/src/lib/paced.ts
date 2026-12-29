/**
 * Drawing for what arrives faster than it can be read: `ask` as often as you like, `draw` runs once for all of it, at most every `every` ms.
 * A draw that takes long is followed by a rest twice as long, so that a flood never takes the page for itself.
 */
export interface Paced { ask(): void; /** Draws now what was asked for and not drawn yet. */ flush(): void; stop(): void }

const LONGEST = 1000

export function paced(draw: () => void, every: number): Paced {
  let timer: ReturnType<typeof setTimeout> | undefined, rest = every
  const stop = () => { clearTimeout(timer); timer = undefined }
  const run = () => {
    stop()
    const began = performance.now()
    draw()
    // React may draw a little later than it is told to: this comes behind it
    setTimeout(() => { rest = Math.min(LONGEST, Math.max(every, (performance.now() - began) * 2)) }, 0)
  }
  return { ask() { timer ??= setTimeout(run, rest) }, flush() { if (timer !== undefined) run() }, stop }
}
