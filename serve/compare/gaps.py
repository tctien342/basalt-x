"""What the light browser of the check has not, or only seems to have: an answer is never blamed for that. The list is data (gaps.json), made from what two browsers offer:

    python -m serve.compare.gaps VENV LIGHTPANDA CHROME_HEADLESS_SHELL > serve/compare/gaps.json

VENV is the sandbox's. Make it anew when the light browser changes its version. FAKES and LAYOUT are written by hand: they are there, but what they say is not real. Stdlib only."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

DATA = Path(__file__).parent / "gaps.json"
FAKES = {"getImageData": "canvas pixels", "toDataURL": "canvas pixels", "toBlob": "canvas pixels", "measureText": "text measures on a canvas", "Worker": "background scripts (Worker)", "SharedWorker": "background scripts (Worker)",
         "serviceWorker": "background scripts (Worker)", "naturalWidth": "picture sizes", "naturalHeight": "picture sizes", "gridTemplateColumns": "grid layout", "gridTemplateRows": "grid layout",
         "elementFromPoint": "page layout", "elementsFromPoint": "page layout"}
LAYOUT = set("offsetWidth offsetHeight offsetTop offsetLeft clientWidth clientHeight scrollWidth scrollHeight scrollTop getBoundingClientRect getClientRects getBBox getComputedTextLength getPointAtLength innerWidth innerHeight".split())
WORDS = ((r"webgl", "WebGL"), (r"gpu", "WebGPU"), (r"audio|oscillator|analyser|biquad|gainnode|panner|waveshaper|^delaynode|convolver|createdelay|channelsplitter|channelmerger", "Web Audio"),
         (r"speech", "speech"), (r"^rtc", "WebRTC"), (r"media|capture|pictureinpicture", "media recording"), (r"gamepad", "gamepads"), (r"^svg", "SVG functions"), (r"canvas|imagebitmap|^createimagebitmap", "canvas functions"),
         (r"^css|computedstylemap", "CSS functions"), (r"viewtransition", "view transitions"), (r"animation|keyframe|timeline", "animation functions"), (r"pointerlock|movement[xy]", "pointer lock"), (r"midi", "MIDI"), (r"^xr|^navigator\.xr", "WebXR"))
_NAME = re.compile(r"[A-Za-z_$][\w$]*")
_NO_GLOBAL = re.compile(r"([A-Za-z_$][\w$]*) is not defined")
_NO_MEMBER = re.compile(r"([A-Za-z_$][\w$]*)(?:\(\.\.\.\))? is not (?:a function|a constructor|iterable)|Failed to execute '([\w$]+)' on|Failed to construct '([\w$]+)'")
_KINDS = re.compile(r"""getContext\s*\(\s*[`'"](?:experimental-)?(webgl2?|webgpu|bitmaprenderer)""", re.I)


def everyday(name: str) -> bool:
    """A word that a page has for itself too (find, x, Origin): it counts only when the error itself names it."""
    return re.fullmatch(r"[A-Z]?[a-z]*", name) is not None


class Gaps:
    def __init__(self, path: Path = DATA):
        doc = json.loads(path.read_text())
        self.version, self.globals, self.members, self.elsewhere = doc["version"], set(doc["globals"]), doc["members"], doc["elsewhere"]

    def _word(self, name: str) -> str:
        if name in FAKES:
            return FAKES[name]
        for of in (name, self.members.get(name) or self.elsewhere.get(name, "")):
            if word := next((w for pattern, w in WORDS if re.search(pattern, of.lower())), None):
                return word
        return name

    def used(self, source: str, error: str = "", layout: bool = False) -> list[str]:
        """Words for what the page uses of it. `error`: what it names itself counts also when it is an everyday word, or a name that this browser has elsewhere. `layout`: measures of the page count too."""
        names = set(_NAME.findall(source))
        found = {self._word(n) for n in names if n in FAKES or (n in self.globals or n in self.members) and not everyday(n)}
        found |= {self._word(m[1]) for m in _NO_GLOBAL.finditer(error) if m[1] in self.globals}
        found |= {self._word(n) for m in _NO_MEMBER.finditer(error) for n in m.groups() if n and (n in self.globals or n in self.members or n in self.elsewhere or n in FAKES)}
        found |= {"WebGL" if m[1].lower().startswith("webgl") else "WebGPU" if m[1].lower() == "webgpu" else "canvas functions" for m in _KINDS.finditer(source)}
        if layout and names & LAYOUT:
            found.add("page layout")
        return sorted(found)[:6]


def difference(light: dict, full: dict) -> dict:
    """What `full` offers and `light` does not. `members`: names that it has nowhere, `elsewhere`: that it has, but not there; {name: the interface}."""
    there, anywhere, members, elsewhere = set(light["globals"]), {n for names in light["members"].values() for n in names}, {}, {}
    for owner, names in sorted(full["members"].items(), key=lambda x: (len(x[0]), x[0])):
        if owner in light["members"]:
            for name in set(names) - set(light["members"][owner]):
                if name.isidentifier():
                    (elsewhere if name in anywhere or name in there else members).setdefault(name, owner)
    return {"globals": sorted(k for k in full["globals"] if k not in there and k.isidentifier()), "members": dict(sorted(members.items())), "elsewhere": dict(sorted(elsewhere.items()))}


def main() -> int:
    from serve.compare.check import Checker
    venv, *programs = sys.argv[1:]
    light, full = (Checker(venv, program).run("<!doctype html><canvas></canvas>", "probe") for program in programs)
    if not light or not full:
        print("a browser did not start", file=sys.stderr)
        return 1
    print(json.dumps({"version": light["program"], "against": full["program"], **difference(light["offers"], full["offers"])}, indent=0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
