"""What the light browser of the check has not, or only seems to have: an answer is never blamed for that. It counts when the page really touches it while it runs, not when a name like it
stands in the source: `script` makes the browser say so. The list is data (gaps.json), made from what two browsers offer:

    python -m serve.compare.gaps VENV LIGHTPANDA CHROME_HEADLESS_SHELL > serve/compare/gaps.json

VENV is the sandbox's. Make it anew when the light browser changes its version. FAKES and LAYOUT are written by hand: they are there, but what they say is not real. Stdlib only."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

DATA = Path(__file__).parent / "gaps.json"
MARK = "basalt-touched "            # in_browser.py knows it too
_WORKER, _PIXELS, _PICTURE, _GRID, _PAGE = "background scripts (Worker)", "canvas pixels", "picture sizes", "grid layout", "page layout"
FAKES = {" Worker": _WORKER, " SharedWorker": _WORKER, "Navigator serviceWorker": _WORKER, "CanvasRenderingContext2D getImageData": _PIXELS, "OffscreenCanvasRenderingContext2D getImageData": _PIXELS,
         "HTMLCanvasElement toDataURL": _PIXELS, "HTMLCanvasElement toBlob": _PIXELS, "OffscreenCanvas convertToBlob": _PIXELS, "HTMLImageElement naturalWidth": _PICTURE, "HTMLImageElement naturalHeight": _PICTURE,
         "CSSStyleDeclaration gridTemplateColumns": _GRID, "CSSStyleDeclaration gridTemplateRows": _GRID, "Document elementFromPoint": _PAGE, "Document elementsFromPoint": _PAGE}
# Numbers that are not those of a real page: they may be why a page hangs, is empty or gives a call a number that it refuses, but not why something is undefined.
LAYOUT = {f"{owner} {name}" for owner, names in (("HTMLElement", "offsetWidth offsetHeight offsetTop offsetLeft"), ("Element", "clientWidth clientHeight scrollWidth scrollHeight scrollTop getBoundingClientRect getClientRects"),
                                                 ("Range", "getBoundingClientRect getClientRects"), ("SVGGraphicsElement", "getBBox"), ("SVGTextContentElement", "getComputedTextLength"), ("SVGGeometryElement", "getPointAtLength getTotalLength"),
                                                 ("CanvasRenderingContext2D", "measureText"), ("OffscreenCanvasRenderingContext2D", "measureText")) for name in names.split()}
WORDS = ((r"webgl", "WebGL"), (r"gpu", "WebGPU"), (r"audio|oscillator|analyser|biquad|gainnode|panner|waveshaper|^delaynode|convolver|createdelay|channelsplitter|channelmerger", "Web Audio"),
         (r"speech", "speech"), (r"^rtc", "WebRTC"), (r"media|capture|pictureinpicture", "media recording"), (r"gamepad", "gamepads"), (r"^svg", "SVG functions"), (r"canvas|imagebitmap|^createimagebitmap", "canvas functions"),
         (r"^css|computedstylemap", "CSS functions"), (r"viewtransition", "view transitions"), (r"animation|keyframe|timeline", "animation functions"), (r"pointerlock|movement[xy]", "pointer lock"), (r"midi", "MIDI"), (r"^xr|^navigator\.xr", "WebXR"))
_SCRIPT = """(() => {
  const say = console.debug.bind(console), said = new Set(), hit = n => { if (!said.has(n)) { said.add(n); say(%s + n) } };
  const kinds = c => { const get = c && c.prototype.getContext; if (get) c.prototype.getContext = function (kind, ...more) { if (/webgl|webgpu|bitmaprenderer/i.test(kind)) hit("getContext " + String(kind).toLowerCase()); return get.call(this, kind, ...more) } };
  kinds(window.HTMLCanvasElement); kinds(window.OffscreenCanvas);
  const watch = (o, owner, name, missing) => {
    if (!o || missing && name in o) return;
    const was = Object.getOwnPropertyDescriptor(o, name);
    try { Object.defineProperty(o, name, { configurable: true, enumerable: !!was && was.enumerable,
      get() { hit(owner + " " + name); return was && (was.get ? was.get.call(this) : was.value) },
      set(value) { if (was && was.set) was.set.call(this, value); else Object.defineProperty(this, name, { value, writable: true, configurable: true, enumerable: true }) } }) } catch {}
  };
  const of = owner => !owner ? window : owner === "Math" || owner === "CSS" ? window[owner] : window[owner] && window[owner].prototype;
  const missing = %s, there = %s;
  const all = Object.entries(missing).map(([owner, names]) => [of(owner), owner, names]);
  for (const [o, owner, name] of there.map(x => x.split(" ")).map(([owner, name]) => [of(owner), owner, name])) watch(o, owner, name, false);
  for (const [o, owner, names] of all) for (const name of names) watch(o, owner, name, true);
})()"""


class Gaps:
    def __init__(self, path: Path = DATA):
        doc = json.loads(path.read_text())
        self.version, self.missing = doc["version"], doc["missing"]     # {interface, "" for the window: [names]}

    def script(self) -> str:
        """Runs in the page before all else: "INTERFACE NAME" goes to the console, after MARK, when the page touches it. What is missing stays undefined, and a page may put its own there.
        `"x" in window` is true then, so the errors of such a run are not the page's."""
        return _SCRIPT % (json.dumps(MARK), json.dumps(self.missing), json.dumps(sorted({*FAKES, *LAYOUT})))

    def words(self, touched: list[str], layout: bool = False) -> list[str]:
        """What that is, for people. `layout`: the measures of the page count too."""
        return sorted({_word(*t.split(" ", 1)) for t in touched if t not in LAYOUT} | ({_PAGE} if layout and LAYOUT.intersection(touched) else set()))[:6]


def _word(owner: str, name: str) -> str:
    if owner == "getContext":
        return "WebGPU" if name == "webgpu" else "WebGL" if "webgl" in name else "canvas functions"
    return FAKES.get(f"{owner} {name}") or next((w for of in (name, owner) for pattern, w in WORDS if re.search(pattern, of.lower())), name)


def difference(light: dict, full: dict) -> dict:
    """{interface: the names that it has in `full` and not in `light`}, each at the topmost interface of `light` only; "" is the window."""
    lacks = {owner: set(names) - set(light["members"][owner]) for owner, names in full["members"].items() if owner in light["members"]}
    out = {"": sorted(set(full["globals"]) - set(light["globals"]))}
    for owner, names in sorted(lacks.items()):
        up = light["parents"].get(owner)
        if left := sorted(n for n in names - lacks.get(up, set()) if n.isidentifier()):
            out[owner] = left
    return out


def main() -> int:
    from serve.compare.check import Checker
    venv, *programs = sys.argv[1:]
    light, full = (Checker(venv, program).run("<!doctype html><canvas></canvas>", "probe") for program in programs)
    if not light or not full:
        print("a browser did not start", file=sys.stderr)
        return 1
    rows = ",\n".join(f"{json.dumps(k)}: {json.dumps(v)}" for k, v in difference(light["offers"], full["offers"]).items())
    print(f'{{"version": {json.dumps(light["program"])}, "against": {json.dumps(full["program"])}, "missing": {{\n{rows}\n}}}}')
    return 0


if __name__ == "__main__":
    sys.exit(main())
