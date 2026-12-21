// Legacy hash deep links (DESIGN.md §11): #monitor / #api-monitor / #requests
// land on the monitor route, #console on overview, #notes/<cat>/<n> on /notes
// keeping the sub-route hash for the notes feature. The redirect replaces its
// history entry, so Back never lands between the alias and the target.
import { useEffect } from "react"
import { useLocation, useNavigate } from "react-router"

import { TAB_META, tabFromHash } from "./routes"

export function LegacyHashRedirect() {
  const location = useLocation()
  const navigate = useNavigate()

  useEffect(() => {
    const found = tabFromHash(location.hash)
    if (!found) return
    const target = TAB_META[found.tab].path
    if (target === location.pathname) return // same tab: the hash is this tab's own state
    // Keep the sub-route only when the hash actually carries one ("notes/x"),
    // so "#monitor" does not leave a pointless "#monitor" behind. The hash
    // belongs to the To object — react-router v8 has no hash option.
    navigate(
      { pathname: target, hash: found.rest.includes("/") ? found.rest : undefined },
      { replace: true },
    )
  }, [location.hash, location.pathname, navigate])

  return null
}