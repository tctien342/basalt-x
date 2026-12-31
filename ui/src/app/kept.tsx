/**
 * The pages one goes to and fro between stay as they were left: words typed in a search, what was unfolded, the scroll place. `<Activity>` hides them and ends
 * their effects, so a hidden page asks the server for nothing; what it reads from the engine and from the address stands still too. Coming back, the old
 * content is there at once and each feed is read again. Which views do so is said in `routes.tsx` (`kept`); the others begin anew.
 */
import { Activity, use, useLayoutEffect, useRef, useState, type CSSProperties, type ReactNode } from "react"
import { UNSAFE_LocationContext as LocationContext, useOutlet } from "react-router"
import { cn } from "cn"

import { EngineHeld } from "./engine"
import { HeadContext, type Head } from "./page"

/** So many are kept at most, with the open one; the one left longest ago goes. */
const MOST = 5

/** What a hidden page has for its head: still one, or `Page` would draw all of itself anew, but nowhere to put anything. */
const AWAY: Head = { note: null, actions: null, tell: () => {} }

interface Place { id: string; of: string; kept: boolean; order: number; /** It was here before and is shown again. */ again: boolean; headed: boolean; page: ReactNode; at: React.ContextType<typeof LocationContext> }

/** Under `id` a page goes on; another one of the same entry (`of`) comes in from the side its tab lies on (`order`). */
export function KeptPages({ id, of, kept, order, head, className }: { id: string; of: string; kept: boolean; order: number; head: Head | null; className?: string }) {
  const page = useOutlet(), at = use(LocationContext)
  const [places, setPlaces] = useState<Place[]>(() => [{ id, of, kept, order, again: false, headed: !!head, page, at }]), [from, setFrom] = useState(0)     // the open one is the last
  const open = places.at(-1)!
  if (open.id !== id || open.page !== page || open.at !== at || open.headed !== !!head) {
    const again = open.id === id ? open.again : places.some((p) => p.id === id)
    setPlaces([...places.filter((p) => p.id !== id && p.kept), { id, of, kept, order, again, headed: !!head, page, at }].slice(-MOST))
    if (open.id !== id) setFrom(open.of === of ? Math.sign(order - open.order) || 1 : 0)
  }
  const tops = useRef(new Map<string, number>())
  useLayoutEffect(() => {
    const main = document.getElementById("main"), all = tops.current
    if (!main) return
    const top = kept ? all.get(id) ?? 0 : 0
    main.scrollTop = top
    // the shared head gets this page's line only now, and with it the page its whole height
    const late = main.scrollTop < top ? requestAnimationFrame(() => { main.scrollTop = top }) : 0
    const moved = () => { all.set(id, main.scrollTop) }
    main.addEventListener("scroll", moved, { passive: true })
    return () => { cancelAnimationFrame(late); main.removeEventListener("scroll", moved) }
  }, [id, kept])
  // in one order, whichever is open: a page that is moved in the document loses its scroll places
  return places.toSorted((a, b) => (a.id < b.id ? -1 : 1)).map((p) => {
    const shown = p === open
    return (
      <EngineHeld key={p.id} held={!shown}>
        <LocationContext value={p.at}>
          <HeadContext value={shown ? head : p.headed ? AWAY : null}>
            <Activity mode={shown ? "visible" : "hidden"}>
              <Shown again={p.again} from={from} className={shown ? className : undefined}>{p.page}</Shown>
            </Activity>
          </HeadContext>
        </LocationContext>
      </EngineHeld>
    )
  })
}

function Shown({ again, from, className, children }: { again: boolean; from: number; className?: string; children: ReactNode }) {
  const box = useRef<HTMLDivElement>(null)
  useLayoutEffect(() => {
    // what is shown again begins its animations again; all that had come in before is simply there
    if (again) for (const a of box.current!.getAnimations?.({ subtree: true }) ?? []) if (a.effect?.getComputedTiming().iterations !== Infinity && (a.effect as KeyframeEffect).target !== box.current) a.finish()
  }, [again])
  return <div ref={box} data-page className={cn("min-w-0", from !== 0 && "swap", className)} style={{ "--from": from } as CSSProperties}>{children}</div>
}
