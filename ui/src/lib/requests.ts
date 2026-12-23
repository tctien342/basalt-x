import type { MetricsRequest } from "@/api/types"

/** The requests a client sent. The server reads the fixed part of each alias's prompt ahead by itself (a warm start, one token); such a row came over no API path. */
export const clientRequests = (requests: readonly MetricsRequest[] = []): MetricsRequest[] => requests.filter((r) => r.path !== null)

/** What to say when no client's request is listed: the server sends only its last ones, and warm starts may have pushed the others out. */
export const noneListed = (requests: readonly MetricsRequest[]): string => (requests.length ? "Only warm starts lately" : "No request since the start")
