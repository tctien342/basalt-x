/** Why the server could not do something. GitHub's limit is said in the reader's own time, with the way to the token. */
import { Link } from "react-router"

import { ApiError } from "@/api/client"
import { clock } from "@/lib/format"
import { toast } from "./toast"

/** `limit` of serve/github.py: until when, and whether a token was used. */
export interface Limit { until: number; named: boolean }
export interface Failed { error?: string | null; limit?: Limit | null }

/** What an error of a request says. */
export function failed(e: unknown): Failed {
  const limit = e instanceof ApiError ? (e.data as { error?: { limit?: Limit } } | null)?.error?.limit : null
  return { error: e instanceof Error ? e.message : String(e), limit }
}

export function Failure({ error, limit }: Failed) {
  if (!limit) return <>{error}</>
  return (
    <>
      GitHub’s limit is reached until {clock(limit.until + 59).slice(0, 5)}
      {limit.named ? "" : <>; <Link to="/engine/settings?open=access" className="rounded-sm underline underline-offset-3">a token</Link> raises it</>}
    </>
  )
}

/** An error for people. */
export const words = (e: unknown): string => (e instanceof TypeError ? "The server does not answer." : e instanceof ApiError && e.status === 404 ? "It is not there any more." : e instanceof Error ? e.message : String(e))
/** Does it, and says so when it cannot be done. */
export const tried = (act: Promise<unknown>): void => { act.catch((e) => toast(words(e), { tone: "err" })) }
