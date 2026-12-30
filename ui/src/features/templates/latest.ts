/** Asks again while something is being typed: a moment after the last change, one question at a time, and only the answer to the newest question is shown. */
export interface Latest<Q> { ask(q: Q): void; /** At once, without the moment. */ now(q: Q): void; stop(): void }
export function latest<Q, A>(run: (q: Q, signal: AbortSignal) => Promise<A>, show: { asking(q: Q): void; got(q: Q, a: A): void; failed(q: Q, e: unknown): void }, ms: number): Latest<Q> {
  let n = 0, timer: ReturnType<typeof setTimeout> | undefined, ctl: AbortController | undefined
  const now = (q: Q) => {
    clearTimeout(timer); ctl?.abort()
    const mine = ++n, own = ctl = new AbortController()
    show.asking(q)
    // a server that does not notice the abort answers late: the number decides
    run(q, own.signal).then((a) => { if (mine === n) show.got(q, a) }, (e) => { if (mine === n) show.failed(q, e) })
  }
  return {
    now,
    ask(q) { clearTimeout(timer); timer = setTimeout(() => now(q), ms) },
    stop() { clearTimeout(timer); ctl?.abort(); n++ },
  }
}
