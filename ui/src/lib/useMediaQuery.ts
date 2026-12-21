import { useEffect, useState } from "react"

/** Reactive matchMedia: the shell's nav breakpoint and the auto theme both need it. */
export function useMediaQuery(query: string): boolean {
  const [matches, setMatches] = useState(() =>
    typeof matchMedia === "function" ? matchMedia(query).matches : false,
  )
  useEffect(() => {
    if (typeof matchMedia !== "function") return
    const mql = matchMedia(query)
    const onChange = (event: MediaQueryListEvent) => setMatches(event.matches)
    setMatches(mql.matches)
    mql.addEventListener("change", onChange)
    return () => mql.removeEventListener("change", onChange)
  }, [query])
  return matches
}