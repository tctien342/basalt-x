/** How smoothly this browser draws the page, for `?perf` in the address: measured here and sent nowhere. */
import { useEffect, useState } from "react"

import { perf } from "@/lib/perf"

interface Second { fps: number; /** The longest wait between two pictures of the page. */ worst: number; busy: number; scene: number; came: number; used: number }

export function PerfPanel() {
  const [seconds, setSeconds] = useState<Second[]>([])
  useEffect(() => {
    let raf = 0, count = 0, worst = 0, busy = 0, before = performance.now(), began = before, was = { ...perf }
    const step = (now: number) => {
      count++; worst = Math.max(worst, now - before); before = now
      if (now - began >= 1000) {
        const per = 1000 / (now - began), next = { fps: count * per, worst, busy: busy * per, scene: (perf.frames - was.frames) * per, came: perf.came - was.came, used: perf.used - was.used }
        setSeconds((all) => [...all, next].slice(-30))
        count = worst = busy = 0; began = now; was = { ...perf }
      }
      raf = requestAnimationFrame(step)
    }
    raf = requestAnimationFrame(step)
    const long = typeof PerformanceObserver !== "undefined" && PerformanceObserver.supportedEntryTypes?.includes("longtask") ? new PerformanceObserver((l) => { for (const e of l.getEntries()) busy += e.duration }) : null
    long?.observe({ entryTypes: ["longtask"] })
    return () => { cancelAnimationFrame(raf); long?.disconnect() }
  }, [])
  const s = seconds.at(-1), top = (k: keyof Second) => Math.max(0, ...seconds.map((x) => x[k]))
  const rows: [string, string][] = s ? [
    ["Page", `${s.fps.toFixed(0)} frames/s`], ["Longest wait", `${s.worst.toFixed(0)} ms, in 30 s ${top("worst").toFixed(0)} ms`], ["Page held up", `${s.busy.toFixed(0)} ms/s, at most ${top("busy").toFixed(0)}`],
    ["3D picture", `${s.scene.toFixed(0)} frames/s, ${perf.size}`], ["Card, a 3D frame", perf.gpu === null ? "this browser does not say" : `${perf.gpu.toFixed(1)} ms`], ["Drawn by", perf.card || "unknown"], ["Engine readings", `${s.came} came, ${s.used} used`],
  ] : [["Page", "measuring"]]
  return (
    <dl aria-label="Drawing figures" className="num pointer-events-none fixed bottom-3 left-3 z-60 grid max-w-96 grid-cols-[auto_minmax(0,1fr)] gap-x-3 rounded-md border border-line bg-surface px-3 py-2 text-xs">
      {rows.map(([k, v]) => <div key={k} className="contents"><dt className="text-fg-3">{k}</dt><dd className="[overflow-wrap:anywhere]">{v}</dd></div>)}
    </dl>
  )
}
