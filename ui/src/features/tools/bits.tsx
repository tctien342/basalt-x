import type { ReactNode } from "react"
import { Link } from "react-router"
import { IconArrowLeft } from "@tabler/icons-react"
import { cn } from "cn"

import { Badge, Status } from "@/components/ui/badge"
import { Lines } from "@/features/script/Code"
import { ago, duration, int } from "@/lib/format"
import { useNow } from "@/lib/useNow"
import { differences, type LastRun, type Tool, type ToolDraft } from "./domain"

const BADGES = { sandbox: ["Sandbox", "No network and no files"], net: ["Sandbox, network", "No files, but the internet and the local network"], system: ["System", "Runs commands on this machine"] } as const
export const KindBadge = ({ kind }: { kind: Tool["kind"] }) => (kind === "builtin" ? null : <Badge title={BADGES[kind][1]}>{BADGES[kind][0]}</Badge>)
export const took = (ms: number): string => (ms < 1000 ? `${int(ms)} ms` : duration(ms / 1000))
export const Ended = ({ ok, children }: { ok: boolean; children?: ReactNode }) => <Status tone={ok ? "ok" : "err"} className={cn(!ok && "text-err")}>{ok ? "Worked" : "Failed"}{children}</Status>
/** "Last run 5 min ago, 412 ms" */
export function LastRunLine({ last, none }: { last?: LastRun | null; none: string }) {
  const now = useNow()
  return last ? <>Last run {ago(last.at, now)}, {last.ok ? took(last.ms) : <span className="text-err">failed</span>}</> : <>{none}</>
}

export const Text = ({ label, children, tone }: { label: string; children: string; tone?: "err" }) => (
  <div>
    <p className="mb-1 text-sm text-fg-3">{label}</p>
    <pre tabIndex={0} aria-label={label} className={cn("m-0 max-h-72 overflow-auto rounded-md bg-raised px-3 py-2 font-mono text-sm leading-6 whitespace-pre-wrap [overflow-wrap:anywhere]", tone === "err" && "text-err")}>{children}</pre>
  </div>
)

/** Two states of a tool, only what differs, line by line. */
export function Differences({ from, to }: { from: ToolDraft; to: ToolDraft }) {
  const list = differences(from, to)
  if (!list.length) return <p className="text-sm text-fg-3">Nothing is different.</p>
  return <div className="flex flex-col gap-3">{list.map((d) => <div key={d.label} className="flex flex-col gap-1.5"><p className="text-sm font-medium">{d.label}</p><Lines label={`${d.label}: what changed`} lines={d.lines} /></div>)}</div>
}

export const toTools = <Link to="/tools" className="inline-flex items-center gap-1 rounded-sm text-fg-2 underline-offset-3 hover:text-fg hover:underline"><IconArrowLeft className="size-4" />All tools</Link>
