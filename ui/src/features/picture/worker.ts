// Our own grounds, drawn beside the page (run.ts).
import { atOf, look, type Fault, type Spec } from "./ground"
import { GROUNDS } from "./grounds"

const own = globalThis as unknown as { onmessage: ((e: MessageEvent<{ n: number; id: string; spec: Spec }>) => void) | null; postMessage(m: unknown, t?: Transferable[]): void }
own.onmessage = ({ data: { n, id, spec } }) => {
  try {
    const canvas = new OffscreenCanvas(Math.round(spec.w * spec.scale), Math.round(spec.h * spec.scale)), x = canvas.getContext("2d")!
    x.scale(spec.scale, spec.scale)
    GROUNDS.find((g) => g.id === id)!.draw(x, atOf(spec))
    const seen = look(canvas, spec, (w, h) => new OffscreenCanvas(w, h)), picture = canvas.transferToImageBitmap()
    own.postMessage({ n, picture, ...seen }, [picture])
  } catch (e) { own.postMessage({ n, faults: [{ kind: "script", text: e instanceof Error ? e.message : String(e) } satisfies Fault] }) }
}
