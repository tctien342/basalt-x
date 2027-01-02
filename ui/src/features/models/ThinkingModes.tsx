import { useState } from "react"

import { api } from "@/api/client"
import { WhoDoes } from "@/features/engine/helper-panel"
import { Confirm } from "@/components/ui/overlay"
import { Field } from "@/components/ui/fields"
import { Select, SelectMany } from "@/components/ui/select"
import { ABOUT, AUTO, ALL_MODES, BY, settingsOf, titleOf, withSettings, type By } from "@/features/thinking/modes"
import { usePoll } from "@/lib/usePoll"
import { Explained, ModesArt } from "./Art"
import type { Defaults } from "./domain"

/** Which thinking modes an alias has, which one a request that names none gets, and who chooses in Auto. Nothing on a server that does not say what its model can do. */
export function ThinkingModes({ defaults, base, away = false, switchable, onChange }: { defaults: Defaults; base: string | null; /** Of a model that is not in use. */ away?: boolean; /** A chat can change its level without being read again. */ switchable: boolean; onChange(defaults: Defaults): void }) {
  const { data } = usePoll("thinking-models", async () => (await api.models()).data ?? [], { intervalMs: 60_000 }), [ask, setAsk] = useState<By | null>(null)
  // a model that is not in use is not in the list: then the levels of the one that is, or all there are
  const listed = data?.find((m) => m.id === base), can = (listed ?? data?.[0])?.reasoning, known = can?.levels ?? [], levels = data && away && known.length < 2 ? ALL_MODES : known
  if (levels.length < 2) return null
  const server = can?.own_modes || away ? "" : can?.default_effort ?? "", { modes, auto, usual } = settingsOf(defaults, levels), offered = modes.length ? modes : levels
  const set = (change: Parameters<typeof withSettings>[3], from = defaults) => onChange(withSettings(from, levels, server || levels.at(-1)!, change))
  const option = (value: string) => ({ value, title: titleOf(value), about: ABOUT[value] })
  return (
    <div className="grid gap-3">
      <Explained art={<ModesArt levels={levels} on={offered} start={auto?.start ?? (usual === AUTO ? "" : usual)} by={usual === AUTO ? auto?.by : undefined} />}>
        {usual === AUTO && auto ? BY[auto.by].about : modes.length ? "A request that asks for a mode this alias does not have runs in its default." : "Every mode the model has. A request that names none runs in the default."}
      </Explained>
      <div className="grid gap-4 sm:grid-cols-2">
        <Field label="Thinking modes" hint="What a request can choose here.">
          {(c) => <SelectMany {...c} className="w-full" value={modes} onChange={(to) => set({ modes: to })} options={[{ value: "", title: "All of the model's", about: "This alias leaves nothing out." }, ...[...levels, ...modes.filter((m) => !levels.includes(m))].map(option)]} />}
        </Field>
        <Field label="Auto" hint={switchable ? undefined : "Not with this model: it cannot change its thinking in a running chat."}>
          {(c) => <Select {...c} className="w-full" disabled={!switchable && !auto} value={auto?.by ?? ""} onChange={(by) => (by && defaults.thinking_switch === "off" ? setAsk(by as By) : set({ by: by as By | "" }))}
            options={[{ value: "", title: "Not offered", about: "A request that asks for auto gets the default." }, ...(Object.keys(BY) as By[]).map((value) => ({ value, ...BY[value] }))]} />}
        </Field>
        <Field label="Default mode" hint="For requests that name none.">
          {(c) => <Select {...c} className="w-full" value={usual} onChange={(to) => set({ usual: to })} options={[
            ...(auto ? [{ value: AUTO, title: "Auto", about: BY[auto.by].title + "." }] : []), ...(modes.length ? [] : [{ value: "", title: server ? `As the server is set (${titleOf(server)})` : "As the server is set" }]), ...offered.map(option)]} />}
        </Field>
        {auto ? (
          <Field label={auto.by === "model" ? "Auto begins with" : "When it is not sure"} hint={auto.by === "model" ? "Every new conversation starts there." : "Also when the choice takes too long."}>
            {(c) => <Select {...c} className="w-full" value={auto.start} onChange={(start) => set({ start })} options={offered.map(option)} />}
          </Field>
        ) : null}
      </div>
      {auto && auto.by !== "model" ? <WhoDoes jobs={["thinking-pick"]} /> : null}
      <Confirm open={!!ask} onOpenChange={(o) => { if (!o) setAsk(null) }} title="Turn on “Change thinking without reading again” too?" danger={false} action="Turn both on"
        description="Auto tells the model its mode inside a running chat, which needs that switch. It is off for this alias."
        onConfirm={() => { const { thinking_switch: _, ...rest } = defaults; set({ by: ask! }, rest) }} />
    </div>
  )
}
