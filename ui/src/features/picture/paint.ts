// A ground by its id, ours or one that a model wrote, with the colours of all that stands on it. No React.
import type { Spec } from "./ground"
import { GROUNDS } from "./grounds"
import { own } from "./own"
import { paintCode, paintOwn } from "./run"
import { styleOf, type Style } from "./style"

/** `ground`: "ember", or "own." with the id of one that a model wrote. Close the picture when it is drawn. */
export async function paint(ground: string, spec: Spec, signal: AbortSignal): Promise<{ picture: ImageBitmap; style: Style }> {
  const house = GROUNDS.find((g) => g.id === ground)
  const painted = house ? await paintOwn(house.id, spec, signal) : await paintCode((await own.whole(ground.slice(4))).code ?? "", spec, signal)
  return { picture: painted.picture, style: styleOf(painted.dark, house?.slab, painted.accent ?? house?.accent) }
}
