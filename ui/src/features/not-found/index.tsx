// The 404 card (plan Task 1 step 3): an unknown path stays inside the shell —
// wordmark and nav intact — and points back at Overview.
import { Link } from "react-router"

import { Button } from "@/components/ui/button"
import { t } from "@/lib/strings"

export default function NotFoundPage() {
  return (
    <section aria-label={t("notfound.title")} className="glass-panel corner-bracket mx-auto mt-10 max-w-md p-5">
      <p className="font-mono text-[10px] uppercase tracking-[0.12em] text-fg-3">404</p>
      <h2 className="mt-1 text-[17px] font-medium text-fg">{t("notfound.title")}</h2>
      <p className="mt-1.5 text-[12.5px] text-fg-2">{t("notfound.body")}</p>
      <Button asChild variant="outline" size="sm" className="mt-4">
        <Link to="/">{t("notfound.home")}</Link>
      </Button>
    </section>
  )
}