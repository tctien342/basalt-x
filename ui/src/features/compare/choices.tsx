// The choices of how pages and drawings are shown, the same over the columns and in the large view, and the mark of each kind.
import { IconCode, IconDeviceDesktop, IconDeviceMobile, IconLetterCase, IconVector } from "@tabler/icons-react"

import { Segmented } from "@/components/ui/segmented"
import type { Width } from "@/features/chat/live-view"
import type { Kind } from "./domain"
import type { View } from "./Output"

export const KIND_ICON: Record<Kind, typeof IconCode> = { text: IconLetterCase, html: IconCode, svg: IconVector }
export const ViewChoice = ({ kind, value, onChange }: { kind: Kind; value: View; onChange(v: View): void }) =>
  <Segmented<View> label="Show as" value={value} onChange={onChange} options={[{ value: "shown", label: kind === "svg" ? "Picture" : "Preview" }, { value: "code", label: "Code" }]} />
export const WidthChoice = ({ value, onChange }: { value: Width; onChange(v: Width): void }) =>
  <Segmented<Width> label="Width of the page" value={value} onChange={onChange} options={[{ value: "desktop", label: <><IconDeviceDesktop aria-hidden="true" className="size-4" /><span className="max-sm:sr-only">Desktop</span></> }, { value: "phone", label: <><IconDeviceMobile aria-hidden="true" className="size-4" /><span className="max-sm:sr-only">Phone</span></> }]} />
