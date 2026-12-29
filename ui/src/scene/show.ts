import { useEffect, useMemo, useState } from "react"

import { useOverview } from "@/features/train/bits"
import { createFollower } from "./feed"

const follow = createFollower()   // one for the page: the picture and the words show the same

/** The training to show, also for a moment after it has ended. */
export function useShow() {
  // `follow` reads the clock: compiled, `tick` would be dropped from the memo and an ended training would stay for good
  "use no memo"

  const { data } = useOverview(), [tick, setTick] = useState(0)
  const show = useMemo(() => { void tick; return follow(data) }, [data, tick])
  useEffect(() => { if (!show?.over) return; const t = setInterval(() => setTick((n) => n + 1), 1000); return () => clearInterval(t) }, [show?.over])
  return show
}
