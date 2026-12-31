/** The parts of the 3D picture in words, each with what is measured of it now. The words to `scene/scene.ts`; no React. */
import { readSpeed, slotAlias, slotRate, slotState, type Frame } from "@/app/engine"
import { copiesASecond, copyHits } from "@/lib/copies"
import { bytes, fixed, int, isNum, percent, tokens } from "@/lib/format"
import { deviceName, guarding, guardText } from "@/lib/guard"
import { slowed, slowText } from "@/lib/heat"
import { doneText, indexing, paceText } from "@/lib/indexing"
import { slotColor, slotName } from "@/lib/slots"
import type { Show } from "@/scene/feed"
import type { Part } from "@/scene/scene"
import { expertsText } from "./slot-experts"
import { cardName, room, trainingNow } from "./readings"

export interface Figure { label: string; value: string; /** A colour of the picture it belongs to. */ color?: string }
export interface Explained { id: Part; name: string; means: string; /** It can be seen in the picture now. */ on: boolean; /** Why it cannot, or that it rests. */ rests?: string; figures: Figure[] }

const COLORS = ["var(--gpu0)", "var(--gpu1)", "var(--ram)", "var(--err)"]

/** Where the lookups of the last second went, as shares of all. Null while there are hardly any. */
export function lookedUp(f: Frame): { place: number; share: number }[] | null {
  const m = f.experts_map, sum = [0, 0, 0, 0]
  m?.tier?.forEach((t, i) => { if (sum[t] !== undefined) sum[t] += m.routed?.[i] ?? 0 })
  const all = sum.reduce((a, b) => a + b, 0)
  return all > 0 ? sum.map((n, place) => ({ place, share: n / all })).filter((x) => x.share > 0) : null
}

export function explained(f: Frame, show: Show | null): Explained[] {
  const boxes = f.sandboxes ?? []
  const slots = f.slots ?? [], at = slots.map((s, i) => ({ s, i })).filter(({ s }) => s.is_processing || s.held), l = f.live, up = !["asleep", "loading", "unloaded"].includes(l.state ?? "")
  const reads = at.filter(({ s }) => s.state === "prefill" && !s.system && !s.held).length, writes = at.filter(({ s }) => s.state === "decoding" && !s.held).length
  const r = room(f), n = f.experts_map?.tier?.length ?? 0, used = lookedUp(f), t = f.table_rows, c = f.expert_copies, hits = c ? copyHits(f.copies_lately ?? c).all.rate : null, x = indexing(f)
  const place = (i: number) => (i < 2 ? cardName(f, i) : i === 2 ? "RAM" : "SSD")
  const picks = at.flatMap(({ s, i }) => {
    const text = expertsText(s), name = slotName(i, s.system), color = slotColor(i, s.system)
    return [...(text?.set ? [{ label: `${name} may use`, value: text.set, color }] : []), ...(text?.k ? [{ label: `${name}, experts a word`, value: text.k, color }] : []), ...(s.is_processing && s.loras?.length ? [{ label: `${name}, LoRA`, value: s.loras.join(", "), color }] : [])]
  })
  const train = show ? trainingNow(show, f) : null, slow = slowed(f.hardware), burns = slow.some((s) => !s.capped), held = guarding(f.hardware)
  return [
    {
      id: "blocks", name: "Blocks: the experts", on: n > 0 && l.state !== "unloaded",
      rests: l.state === "unloaded" ? "No model is loaded" : l.state === "loading" ? "They fill up as the model loads" : l.state === "asleep" ? "Dark while the engine sleeps" : undefined,
      means: `A block stands for ${r && n ? int(Math.round(r.total / n)) : "a few"} experts and a slab for some layers, the first layer at the left. The colour says where they are computed, and the more they are used the brighter they are.`,
      figures: [
        ...(r ? [{ label: `On ${place(0)}`, value: int(r.card0), color: COLORS[0] }, { label: `On ${place(1)}`, value: int(r.card1), color: COLORS[1] }, { label: "Only in RAM", value: int(Math.max(0, r.total - r.card0 - r.card1)), color: COLORS[2] }] : []),
        ...(used ? [{ label: "Used now", value: used.map((u) => `${place(u.place)} ${percent(u.share, 1)}`).join(", ") }] : []),
      ],
    },
    {
      id: "heat", name: "Red blocks and embers: throttled", on: burns, rests: burns ? undefined : "Nothing is throttled",
      means: "A part of the machine is too hot and slows itself down. The blocks it holds up glow red: those of a card, or those in RAM when the memory or the processor is slow. With a hot SSD the bowl is red. Which part it is and for how long is measured.",
      figures: slow.map((s) => ({ label: s.place === "gpu0" || s.place === "gpu1" ? place(s.place === "gpu0" ? 0 : 1) : { ram: "RAM", cpu: "Processor", ssd: "SSD" }[s.place], value: `${slowText(s)}${s.temp === null ? "" : `, ${int(s.temp)} °C`}`, color: s.capped ? undefined : "var(--err)" })),
    },
    {
      id: "shield", name: "Hexagons in the two rings: device guard", on: held.length > 0, rests: held.length ? undefined : f.hardware?.guard?.some((d) => d.hold !== null) ? "No device is close to its limit" : "The guard is off",
      means: "A device is close to the heat at which it would slow itself down, so the guard lets the engine rest between its steps. A shield spreads from the rims of the two rings inwards and brakes the strands: a narrow edge as it begins, closed in full force. Without a guard at work nothing is there. That it holds, and how much, is measured.",
      figures: held.map((d) => ({ label: `${deviceName(d, null)}, at most ${d.hold} °C`, value: `${int(d.temp)} °C, ${guardText(d).toLowerCase()}`, color: "var(--warn)" })),
    },
    {
      id: "wind", name: "Strands: the requests", on: at.length > 0, rests: at.length ? undefined : up ? "Only a stray strand while nobody asks" : undefined,
      means: "Each slot at work sends strands through the blocks in its own colour: broad and fast while it reads a prompt, fine while it writes. Work that waits for you stands still in the air.",
      figures: at.length ? at.map(({ s, i }) => ({ label: `${slotName(i, s.system)}, ${s.system ? "the engine's own" : slotAlias(s, f)}`, value: [slotState(s).word, slotRate(s)].filter(Boolean).join(" "), color: slotColor(i, s.system) })) : [{ label: "Slots at work", value: `0 of ${int((l.slots?.total ?? 0) - (l.slots?.system ?? 0))}` }],
    },
    {
      id: "rings", name: "The two rings", on: reads + writes > 0, rests: reads + writes ? undefined : "Both are grey while nobody asks",
      means: "The left ring lights up while prompts go in, the right one while answers come out. The faster it goes, the brighter they are.",
      figures: [{ label: "Reading", value: reads && readSpeed(f) ? `${int(readSpeed(f))} tok/s` : "0 tok/s", color: "var(--read)" }, { label: "Writing", value: writes && isNum(l.tok_s) ? `${fixed(l.tok_s, 0)} tok/s` : "0 tok/s", color: "var(--ember)" }],
    },
    {
      id: "table", name: "The bowl: n-gram table (PLE)", on: l.state !== "unloaded", rests: !(reads + writes) ? "It turns, and nothing is looked up" : undefined,
      means: "Its plates are the rows that the model looks up for every token. The inner ones are held in RAM, the dark ones are read from the SSD. A lookup lights a plate and sends a beam into the blocks; which plate and which block is not measured.",
      figures: t && t.room > 0 ? [{ label: "Rows in RAM", value: `${tokens(t.held)} of ${tokens(t.room)}`, color: "var(--ram)" }, { label: "Memory", value: bytes(t.bytes) }, ...(isNum(t.ssd_share) ? [{ label: "Read from the SSD now", value: percent(t.ssd_share, 1), color: "var(--fg)" }] : [])] : [],
    },
    {
      id: "copies", name: "The shell: 2-bit copies", on: !!c && c.room > 0, rests: !c || !c.room ? "There is no memory for copies" : copiesASecond(f.copies_lately) ? undefined : "It turns, and no copy is used",
      means: "Small copies in RAM that stand in for experts which no card holds. The part of the shell that stands is their share of all experts. Each wave from the shell to the blocks is copies being used.",
      figures: c ? [{ label: "Copies", value: `${int(c.held)} of ${int(c.experts)} experts`, color: "var(--ram)" }, { label: "Memory", value: `${bytes(c.held * c.bytes)} of ${bytes(c.room * c.bytes)}` }, { label: "Used a second", value: int(copiesASecond(f.copies_lately)) }, ...(hits !== null ? [{ label: f.copies_lately && copyHits(f.copies_lately).all.rate !== null ? "Hits now" : "Hits since the start", value: percent(hits, 1) }] : [])] : [],
    },
    {
      id: "picks", name: "Dark blocks, lightning and braids", on: picks.length > 0, rests: picks.length ? undefined : "No slot at work has such a setting",
      means: "With an expert list a slot picks among some experts only, and the others go dark. Lightning in a slab is a word that takes as many experts as it needs: it jumps from one to the next. A strand wound from several threads runs with LoRA adapters. How many is measured, which blocks is not.",
      figures: picks,
    },
    {
      id: "benches", name: "Glass cubes around the engine: sandboxes", on: boxes.length > 0, rests: !boxes.length ? "No tool of the engine ran in the last 5 minutes" : boxes.some((b) => b.running) ? undefined : "No tool runs this moment",
      means: "A cube for every conversation in which the engine ran tools of its own, such as bash or Python in its sandbox. While a tool works, the small cubes in it move and wind goes to and fro between it and the experts. It has the colour of its slot as long as its chat goes on, then it fades and is gone 5 minutes after the last use. Which experts the wind reaches is not measured.",
      figures: boxes.length ? [{ label: "Running a tool", value: boxes.filter((b) => b.running).map((b) => b.tool).join(", ") || "none" }, { label: "In a chat that goes on", value: int(boxes.filter((b) => b.busy).length) }, { label: "Resting", value: int(boxes.filter((b) => !b.busy).length) }] : [],
    },
    {
      id: "vectors", name: "Rays of light: search vectors", on: !!x, rests: x ? undefined : l.indexing ? "They wait until nobody asks" : "Nothing is being indexed",
      means: "While nobody asks, the engine reads your knowledge sources for the search. Each ray is a passage, eight in a volley. It shoots through all layers, lights the blocks that are needed for a vector, and becomes motes that float at the right ring and go out.",
      figures: x ? [{ label: x.name, value: doneText(x) }, { label: "Speed", value: paceText(x.per_s) || "Not known yet" }, ...(x.layers ? [{ label: "Layers used", value: `${int(x.layers[0])} of ${int(x.layers[1])}` }] : [])] : [],
    },
    {
      id: "training", name: "Green light: a training run", on: !!train, rests: train ? undefined : "No training runs",
      means: "A LoRA is a coil around the blocks, lit as far as its steps are made; its light runs forward and back as in a training step. A knowledge pack uses the bowl: a plate is a name it learns, and it stays lit once the name is learnt.",
      figures: train ? [{ label: train.name, value: train.word, color: "var(--ok)" }, ...(isNum(train.part) ? [{ label: show!.job.pack ? "Names learnt" : "Steps made", value: percent(train.part, 1) }] : []), ...(train.pace ? [{ label: "Speed", value: train.pace }] : [])] : [],
    },
  ]
}
