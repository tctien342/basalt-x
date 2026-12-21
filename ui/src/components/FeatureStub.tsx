// The placeholder every feature tab renders until its feature agent replaces
// the directory (plan Task 1: route stubs — glass panel, title, "in progress").
import { t } from "@/lib/strings"

export function FeatureStub({ title }: { title: string }) {
  return (
    <section aria-label={title} className="glass-panel corner-bracket max-w-3xl p-4">
      <div className="flex items-baseline gap-2.5">
        <h2 className="text-[15px] font-medium text-fg">{title}</h2>
        <span className="rounded border border-border-line bg-surface-2 px-1.5 py-0.5 font-mono text-[9px] uppercase tracking-[0.1em] text-fg-3">
          {t("stub.inProgress")}
        </span>
      </div>
      <p className="mt-2 font-mono text-xs text-fg-3">{t("stub.caption", { tab: title })}</p>
    </section>
  )
}