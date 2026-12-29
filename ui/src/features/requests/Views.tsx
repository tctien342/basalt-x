import { useNavigate } from "react-router"

import { Segmented } from "@/components/ui/segmented"

/** Single requests, or put together to conversations. */
export function Views({ at }: { at: "requests" | "sessions" }) {
  const navigate = useNavigate()
  return <Segmented label="View" value={at} onChange={(v) => void navigate(v === "sessions" ? "/requests/sessions" : "/requests")} options={[{ value: "requests", label: "Requests" }, { value: "sessions", label: "Sessions" }]} />
}
