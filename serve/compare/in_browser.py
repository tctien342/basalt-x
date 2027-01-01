# Runs inside the jail (serve/sandbox.py BrowserSandbox) with PAGE, KIND, PROGRAM and WATCH set in front of it by check.py. It serves the page on the jail's own loopback, opens it in a headless
# browser that speaks CDP (chrome-headless-shell over a pipe, or Lightpanda over its port), waits and prints what happened:
#   {"program", "errors": [{"text", "line", "column", "compile": a script that cannot be read at all, "stack": [[function, line], ...], "code": a line of a shader that stands in the page}],
#    "asks": [addresses that are not the page], "empty", "hangs", "where": [[function, line], ...] where it hangs, "notes": how many console errors, "said": [[text, line], ...] the first of them,
#    "lacks": [what the page asked this browser for in vain], "slow": "drawing" or "workers" took all the time, else None, "remarks": ["lost": a WebGL context, "few": 3D pictures that took long, "plain": a canvas of one colour, else the browser's own words]}
# WATCH (gaps.py, grounds/stand_in.js, else None) is a script for the page to begin with; then "touched" has what it said of the page, and the rest is not the page's own doing.
# KIND "probe": {"program", "offers": what the browser has}, for gaps.py. An exit other than 0 is a fault of the check, not of the page.
import base64
import glob
import http.server
import json
import os
import re
import select
import socket
import struct
import subprocess
import sys
import threading
import time
import urllib.request
import zlib

CDP, PORT = 9222, 8000
URL = f"http://127.0.0.1:{PORT}/page." + KIND        # noqa: F821
START_S, LOAD_S, REST_S = 20.0, 10.0, 3.0            # for the browser to start, for the page to load, to watch it then
HANGS_CPU_S = 6.0                                    # so much work without an answer: the page hangs. CPU time, not the clock: this machine may be busy
SHELL_HANGS_CPU_S = 10.0                             # of the page's own thread, where that is known: a large scene may take its time to be built
DRAWS_S = 12.0                                       # without an answer while it is the drawing that works, not the page's own thread: the software is slow, not the page
DIALOGS = 50
MARK = "basalt-touched "                             # gaps.py's
SEEN = """(() => {
  const asks = [...document.querySelectorAll("img[src],script[src],iframe[src],audio[src],video[src],source[src],embed[src],track[src],link[rel~=stylesheet][href]")].filter(e => !e.closest("noscript")).map(e => e.getAttribute("src") || e.getAttribute("href") || "").filter(Boolean).slice(0, 50);
  let seen = null;
  try { seen = (() => {
    const things = new Set(["img", "canvas", "video", "audio", "input", "button", "textarea", "select", "iframe", "object", "embed", "hr", "progress", "meter", "svg"]);
    const none = new Set(["script", "style", "template", "noscript", "link", "meta", "title", "head", "base"]);
    const drawn = new Set(["path", "rect", "circle", "ellipse", "line", "polyline", "polygon", "text", "image", "use", "foreignobject"]);
    const paint = s => s && ((s.backgroundImage || "none") !== "none" || !/^$|^(transparent|rgba\\(.*, ?0\\))$/.test(s.backgroundColor || "") || ["Top", "Left"].some(k => parseFloat(s["border" + k + "Width"]) > 0) || (s.boxShadow || "none") !== "none");
    const said = e => [...e.childNodes].some(n => n.nodeType === 3 && n.data.trim());
    const pseudo = e => ["::before", "::after"].some(p => { try { return !["", "none", "normal", undefined].includes(getComputedStyle(e, p).content) } catch { return false } });
    const root = document.body || document.documentElement;
    if (!root) return false;
    if (said(root) || pseudo(root)) return true;
    for (const e of root.querySelectorAll("*")) {
      const tag = e.tagName.toLowerCase();
      if (none.has(tag) || e.closest("defs,template,noscript")) continue;
      if (e.checkVisibility && !e.checkVisibility()) continue;
      if (tag !== "svg" && things.has(tag) || tag.includes("-") || drawn.has(tag) || said(e) || pseudo(e) || e.shadowRoot && (said(e.shadowRoot) || e.shadowRoot.querySelector("*:not(style):not(slot):not(script)"))) return true;
      if (tag !== "svg" && paint(getComputedStyle(e))) return true;
    }
    return [...document.querySelectorAll("style")].some(e => /::?(before|after)\\b/.test(e.textContent)) ? null : false;      // Lightpanda does not say what is drawn by those
  })() } catch (e) { seen = null }
  return JSON.stringify({ asks, seen });
})()"""
# What only the page's own calls tell: shaders that do not compile, programs that do not link, contexts that are lost or not given. One thing is changed for the page: when its 3D pictures take
# long without a graphics card, no more of them are asked for after the first two or three.
DRAWS = """(() => {
  const say = console.debug.bind(console), json = JSON.stringify, tell = (kind, text, code) => say("basalt-draws " + json([kind, String(text || "").replace(/\\0/g, "").slice(0, 600), code || ""]));
  const wrap = (o, name, make) => { const was = o && o[name]; if (was) Object.defineProperty(o, name, { value: make(was), writable: true, configurable: true, enumerable: true }) };
  for (const C of [window.WebGLRenderingContext, window.WebGL2RenderingContext]) {
    const p = C && C.prototype; if (!p) continue;
    const { getShaderParameter, getShaderInfoLog, getShaderSource, getProgramParameter, getProgramInfoLog, getAttachedShaders, isContextLost } = p;
    const bad = (gl, s) => getShaderParameter.call(gl, s, 35713) === false && !isContextLost.call(gl);
    wrap(p, "compileShader", was => function compileShader(s) {
      was.call(this, s);
      if (!bad(this, s)) return;
      const log = getShaderInfoLog.call(this, s) || "", line = /ERROR: \\d+:(\\d+)/.exec(log), code = line && (getShaderSource.call(this, s) || "").split("\\n")[line[1] - 1];
      tell("shader", "The " + (getShaderParameter.call(this, s, 35663) === 35633 ? "vertex" : "fragment") + " shader does not compile: " + log.trim(), code);
    });
    wrap(p, "linkProgram", was => function linkProgram(x) {
      was.call(this, x);
      if (getProgramParameter.call(this, x, 35714) !== false || isContextLost.call(this) || (getAttachedShaders.call(this, x) || []).some(s => bad(this, s))) return;
      tell("program", "The shader program does not link: " + (getProgramInfoLog.call(this, x) || "").trim());
    });
  }
  let solid = false, held = false, last = -1, before = 0, slow = 0;
  wrap(window, "requestAnimationFrame", was => function requestAnimationFrame(f) {
    if (typeof f !== "function") return was.call(window, f);
    return was.call(window, t => {
      if (t !== last) {
        const now = performance.now(), took = before ? now - before : 0;
        last = t; before = now; slow = took > 400 ? slow + 1 : 0;
        if (!held && solid && (took > 3000 || slow > 2)) { held = true; tell("few") }
      }
      if (!held) f(t);
    });
  });
  const given = new WeakMap(), gets = C => C && wrap(C.prototype, "getContext", was => function getContext(kind, ...more) {
    const got = was.call(this, kind, ...more);
    if (/^(experimental-)?webgl2?$/.test(kind)) {
      if (got && !given.has(this)) this.addEventListener("webglcontextlost", () => tell("lost"));
      if (!got && !given.has(this) && !was.call(new OffscreenCanvas(1, 1), String(kind).replace("experimental-", ""))) tell("lacks", "WebGL");
    }
    if (got) given.set(this, 1);
    solid = solid || !!got && /webgl|webgpu/.test(kind);
    return got;
  });
  gets(window.HTMLCanvasElement); gets(window.OffscreenCanvas);
  wrap(window.GPU && GPU.prototype, "requestAdapter", was => async function requestAdapter(...more) { const got = await was.apply(this, more); if (!got) tell("lacks", "WebGPU"); return got });
})()"""
CANVAS = """JSON.stringify([...document.querySelectorAll("canvas")].filter(c => !c.checkVisibility || c.checkVisibility()).map(c => c.getBoundingClientRect()).map(r => { const x = Math.max(0, r.left), y = Math.max(0, r.top); return { x, y, width: Math.min(innerWidth, r.right) - x, height: Math.min(innerHeight, r.bottom) - y } }).filter(r => r.width >= 32 && r.height >= 32).slice(0, 3))"""
OFFERS = """(() => {
  const chain = p => { const all = new Set(); for (; p && p !== Object.prototype; p = Object.getPrototypeOf(p)) for (const k of Object.getOwnPropertyNames(p)) if (!/^(on|chrome$|__)|^constructor$/.test(k)) all.add(k); return [...all] };
  const o = { globals: chain(window), members: {}, parents: {} };
  for (const k of o.globals) { let p; try { p = window[k] && window[k].prototype } catch {} if (p && /^[A-Z]/.test(k)) { o.members[k] = chain(p); o.parents[k] = (Object.getPrototypeOf(window[k]) || {}).name || "" } }
  for (const [k, x] of [["Math", Math], ["CSS", window.CSS]]) if (x) o.members[k] = Object.getOwnPropertyNames(x);
  return JSON.stringify(o);
})()"""


class Gone(Exception):
    """The browser or the page's process ended, or it does not do what a browser must."""


class Hangs(Exception):
    pass


class Slow(Exception):
    """The page's own thread waits: for the drawing, which is only as slow as this because no graphics card does it, or for a processor that its workers hold."""


page, asked = zlib.decompress(base64.b64decode(PAGE)), []        # noqa: F821


class Page(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        own = self.path.split("?")[0].split("#")[0] == URL[URL.index("/", 8):]
        if not own and self.path != "/favicon.ico":
            asked.append(self.path)
        self.send_response(200 if own else 404)
        self.send_header("Content-Type", "image/svg+xml; charset=utf-8" if KIND == "svg" else "text/html; charset=utf-8")        # noqa: F821
        self.send_header("Content-Length", str(len(page) if own else 0))
        self.end_headers()
        if own:
            self.wfile.write(page)

    do_POST = do_PUT = do_HEAD = do_GET

    def log_message(self, *_):
        pass


threading.Thread(target=http.server.ThreadingHTTPServer(("127.0.0.1", PORT), Page).serve_forever, daemon=True).start()
light = "lightpanda" in os.path.basename(PROGRAM).lower()        # noqa: F821
ENV = {"HOME": "/tmp", "PATH": "/usr/bin", "LANG": "C.UTF-8", "LIGHTPANDA_DISABLE_TELEMETRY": "true", "DBUS_SESSION_BUS_ADDRESS": "disabled:"}
# The shell keeps its own sandbox, inside the jail. Three-dimensional pictures are drawn by the CPU (SwiftShader: docs/gpu/swiftshader.md of Chromium); there is no graphics card in the jail.
SHELL = ["--remote-debugging-pipe", "--user-data-dir=/tmp/profile", "--disable-setuid-sandbox", "--use-gl=angle", "--use-angle=swiftshader-webgl", "--enable-unsafe-swiftshader",
         "--disable-dev-shm-usage", "--disable-breakpad", "--block-new-web-contents", "--no-first-run", "--disable-background-networking", "--disable-component-update", "--disable-extensions",
         "--disable-sync", "--mute-audio", "--autoplay-policy=no-user-gesture-required", "--window-size=1280,800", "--lang=en-US", "about:blank"]


def start():
    """(the browser, the end to write to, the end to read from: of the shell's pipe)"""
    null = dict(stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=ENV)
    if light:
        return subprocess.Popen([PROGRAM, "serve", "--host", "127.0.0.1", "--port", str(CDP)], **null), None, None        # noqa: F821
    theirs, to = os.pipe()
    back, ours = os.pipe()
    spare = [os.dup(theirs), os.dup(ours)]              # with the four above open these are beyond 4: neither is written over below

    def ends():
        os.dup2(spare[0], 3)
        os.dup2(spare[1], 4)
    got = subprocess.Popen([PROGRAM, *SHELL], preexec_fn=ends, close_fds=False, **null)        # noqa: F821  (every other file of Python's closes itself)
    for x in (theirs, ours, *spare):
        os.close(x)
    return got, to, back


browser, to, back = start()


# -- a WebSocket client, as much of it as CDP needs: for Lightpanda --
def connect():
    until = time.monotonic() + START_S
    while True:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{CDP}/json/version", timeout=5) as got:
                version = json.load(got)
            break
        except (OSError, ValueError):
            if browser.poll() is not None or time.monotonic() > until:
                raise Gone("it did not start") from None
            time.sleep(0.05)
    path = "/" + version["webSocketDebuggerUrl"].split("://", 1)[1].partition("/")[2]
    s = socket.create_connection(("127.0.0.1", CDP), 10)
    s.sendall(f"GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{CDP}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Version: 13\r\nSec-WebSocket-Key: {base64.b64encode(os.urandom(16)).decode()}\r\n\r\n".encode())
    head = b""
    while b"\r\n\r\n" not in head:
        if not (data := s.recv(4096)):
            raise Gone("no WebSocket")
        head += data
    if b" 101 " not in head.split(b"\r\n")[0]:
        raise Gone("no WebSocket")
    return s, head.partition(b"\r\n\r\n")[2], version.get("Browser") or ""


def frame(data, code=1):
    mask, n = os.urandom(4), len(data)
    size = bytes([0x80 | n]) if n < 126 else b"\xfe" + struct.pack(">H", n) if n < 65536 else b"\xff" + struct.pack(">Q", n)
    whole = int.from_bytes(data, "big") ^ int.from_bytes((mask * (n // 4 + 1))[:n], "big") if n else 0
    sock.sendall(bytes([0x80 | code]) + size + mask + whole.to_bytes(n, "big"))


def frames():
    """The whole messages in `buffer`."""
    global buffer, begun
    if not light:
        *whole, buffer = buffer.split(b"\0")
        yield from whole
        return
    while len(buffer) >= 2:
        n, at = buffer[1] & 127, 2
        if n > 125:
            wide = 2 if n == 126 else 8
            if len(buffer) < 2 + wide:
                return
            n, at = int.from_bytes(buffer[2:2 + wide], "big"), 2 + wide
        if len(buffer) < at + n:
            return
        final, code, data = buffer[0] & 128, buffer[0] & 15, buffer[at:at + n]
        buffer = buffer[at + n:]
        if code == 8:
            raise Gone("it closed the connection")
        if code == 9:
            frame(data, 10)
        elif code < 3:
            begun += data
            if final:
                whole, begun = begun, b""
                yield whole


errors, notes, count, session, begun, answers, touched, state = [], 0, 0, None, b"", {}, [], {"loaded": False, "dialogs": 0, "stands": None}
said_, lacks, remarks = [], [], []


def send(method, own=True, **params):
    global count
    count += 1
    at = own if isinstance(own, str) else session if own else None          # `own`: the page, another session (a worker's), or the browser itself
    data = json.dumps({"id": count, "method": method, "params": params, **({"sessionId": at} if at else {})}).encode()
    if light:
        frame(data)
    else:
        data += b"\0"
        while data:
            data = data[os.write(to, data):]
    return count


def worked(what=None):
    """CPU seconds of the browser's processes. Of the shell also "page": the threads that run the pages' scripts, and "drawing": the process that draws."""
    ticks = 0
    for path in glob.glob("/proc/[0-9]*/stat"):
        try:
            pid = path.split("/")[2]
            if int(pid) not in (1, os.getpid()):
                if what and not light:
                    if ("--type=renderer" if what == "page" else "--type=gpu-process") not in open(f"/proc/{pid}/cmdline").read():
                        continue
                    path = f"/proc/{pid}/task/{pid}/stat" if what == "page" else path
                f = open(path).read().rpartition(")")[2].split()
                ticks += int(f[11]) + int(f[12])
        except OSError:
            pass
    return ticks / os.sysconf("SC_CLK_TCK")


def calls(d, whole):
    """[[function, line], ...] of an error, the innermost first, as far as they are in the page's own file."""
    got = [(x.get("functionName") or "", x["url"], x["lineNumber"] + 1) for x in (d.get("stackTrace") or {}).get("callFrames") or []] or \
          [(m[1] or "", m[2], int(m[3])) for m in re.finditer(r"\n    at (?:(.+?) \()?(\S+?):(\d+):\d+\)?", whole)]
    return [[name[:60], line] for name, url, line in got if url.split("#")[0].split("?")[0] == URL][:6]


def heard(m):
    global notes
    p, method = m.get("params") or {}, m.get("method")
    if "id" in m:
        answers[m["id"]] = m
    elif method == "Network.requestWillBeSent":
        if not re.match(r"data:|blob:|about:", p["request"]["url"]):
            asked.append(p["request"]["url"][:500])
    elif method == "Network.webSocketCreated":
        asked.append(p["url"])
    elif method == "Runtime.exceptionThrown":
        d = p["exceptionDetails"]
        thrown = d.get("exception") or {}
        whole = thrown.get("description") or str(thrown.get("value", "")) or ""
        said = whole.split("\n    at ")[0].strip()
        text = d.get("text") or "Uncaught"
        text = said if not text.strip() else text if said and said in text else (text + " " + said).strip()
        frames_ = (d.get("stackTrace") or {}).get("callFrames") or []
        at = next(((x["lineNumber"] + 1, x.get("columnNumber") or 0) for x in (d, *frames_[:1]) if (x.get("url") or URL).split("#")[0].split("?")[0] == URL and x.get("lineNumber") is not None), (None, 0))
        stack = [] if light else calls(d, whole)
        if stack:                                     # where the page's own code stood; the message may speak of another place, as JSON.parse does of its text
            at = (stack[0][1], next((x.get("columnNumber") or 0 for x in frames_ if x["lineNumber"] + 1 == stack[0][1]), 0))
        if "ResizeObserver loop" not in text and len(errors) < 20 and not any(e["text"] == text[:600] for e in errors):
            errors.append({"text": text[:600], "line": at[0], "column": at[1], "compile": said.startswith("SyntaxError:") and not frames_ and "\n    at " not in whole and "Failed to execute" not in said, "stack": stack})
    elif method == "Runtime.consoleAPICalled" and p.get("type") == "error":
        notes += 1
        text = " ".join(str(x.get("value", x.get("description") or x.get("type"))) for x in p.get("args") or []).strip()
        if text and len(said_) < 3 and not light:
            said_.append([text[:600], next((line for _, line in calls(p, "")), None)])
    elif method == "Runtime.consoleAPICalled" and not light and str(said := (p.get("args") or [{}])[0].get("value")).startswith("basalt-draws "):
        kind, text, code = json.loads(said[len("basalt-draws "):])
        if kind == "lacks":
            lacks.append(text)
        elif kind in ("lost", "few"):
            remarks.append(kind)
        elif len(errors) < 20 and not any(e["text"] == text for e in errors):
            stack = calls(p, "")                      # ours is not among them: it has another address
            errors.append({"text": text, "line": stack[0][1] if stack else None, "column": 0, "compile": False, "stack": stack, "code": code[:300], "limit": kind == "program" and re.search(r"too many|exceed|limit|maximum", text, re.I) is not None})
    elif method == "Log.entryAdded" and p["entry"].get("source") == "rendering" and p["entry"]["text"].startswith("WebGL:"):
        remarks.append(re.sub(r"^.*?(WebGL:)", r"\1", p["entry"]["text"])[:300])
    elif method == "Target.attachedToTarget" and session and not light:          # a worker or a frame of its own: its errors and what it asks for count too
        for domain in ("Runtime", "Network"):
            send(domain + ".enable", p["sessionId"])
    elif method == "Debugger.paused":
        if state["stands"] is None:
            send("Debugger.resume", m.get("sessionId") or True)                  # a `debugger` in the page
        else:
            state["stands"] = [[x.get("functionName") or "", x["location"]["lineNumber"] + 1] for x in p["callFrames"] if (x.get("url") or URL) == URL][:6]
    elif method == "Runtime.consoleAPICalled" and WATCH and str(said := (p.get("args") or [{}])[0].get("value")).startswith(MARK):        # noqa: F821
        touched.append(said[len(MARK):])
    elif method == "Page.javascriptDialogOpening":
        state["dialogs"] += 1
        if state["dialogs"] > DIALOGS:
            raise Hangs
        send("Page.handleJavaScriptDialog", accept=True)
    elif method == "Page.loadEventFired":
        state["loaded"] = True
    elif method in ("Inspector.targetCrashed", "Target.targetCrashed"):
        raise Gone("the page's process crashed")


def listen(seconds):
    """Hears what comes for up to so long, returns after each lot."""
    global buffer
    if select.select([sock if light else back], [], [], max(0.0, seconds))[0]:
        if not (data := sock.recv(1 << 16) if light else os.read(back, 1 << 16)):
            raise Gone("it closed the connection")
        buffer += data
        for m in frames():
            heard(json.loads(m))


def ask(method, own=True, must=True, **params):
    """The answer. A page that works on and on without one hangs."""
    ident, whole, began, looked = send(method, own, **params), worked(), worked("page"), time.monotonic()
    since = looked
    while ident not in answers:
        listen(0.25)
        if own and session and time.monotonic() - looked > 1:
            looked = time.monotonic()
            page_s, all_s = worked("page") - began, worked() - whole
            if page_s > (HANGS_CPU_S if light else SHELL_HANGS_CPU_S) and 2 * page_s > all_s:
                raise Hangs
            if not light and looked - since > DRAWS_S and 2 * page_s <= all_s:
                raise Slow
    if "error" in answers[ident] and must:
        raise Gone(f"{method}: {answers[ident]['error'].get('message')}")
    return answers.pop(ident).get("result") or {}


def rest(seconds, until=lambda: False):
    end = time.monotonic() + seconds
    while time.monotonic() < end and not until():
        listen(min(0.25, end - time.monotonic()))


def plain(png):
    """Whether a PNG (8 bits, RGB or RGBA, as the browser makes them) has one colour only."""
    at, packed = 8, b""
    wide, _, _, colour = struct.unpack(">IIBB", png[16:26])
    while at < len(png):
        size = int.from_bytes(png[at:at + 4], "big")
        packed += png[at + 8:at + 8 + size] if png[at + 4:at + 8] == b"IDAT" else b""
        at += size + 12
    step = 4 if colour == 6 else 3
    rows, above, first = zlib.decompress(packed), bytearray(wide * step), None
    for y in range(0, len(rows), wide * step + 1):
        how, row = rows[y], bytearray(rows[y + 1:y + 1 + wide * step])
        for i in range(len(row)):
            a, b, c = row[i - step] if i >= step else 0, above[i], above[i - step] if i >= step else 0
            paeth = min((a, b, c), key=lambda v: abs(a + b - c - v)) if how == 4 else 0
            row[i] = (row[i] + (0, a, b, (a + b) // 2, paeth)[how]) & 255
        first = first or bytes(row[:step])
        if bytes(row) != first * wide:
            return False
        above = row
    return True


out = {"empty": False, "hangs": False, "slow": None, "asks": []}
try:
    if light:
        sock, buffer, program = connect()
    else:
        buffer = b""
        program = ask("Browser.getVersion", False)["product"]
        ask("Browser.setDownloadBehavior", False, must=False, behavior="deny")
    target = ask("Target.createTarget", False, url="about:blank")["targetId"]
    session = ask("Target.attachToTarget", False, targetId=target, flatten=True)["sessionId"]
    ask("Page.enable")
    ask("Runtime.enable")
    for domain in ("Network", "Inspector"):
        ask(domain + ".enable", must=False)
    if not light:
        ask("Log.enable")
        ask("Debugger.enable")
        ask("Target.setAutoAttach", autoAttach=True, waitForDebuggerOnStart=False, flatten=True)
        if not WATCH:        # noqa: F821
            ask("Page.addScriptToEvaluateOnNewDocument", source=DRAWS)
    try:
        if WATCH:        # noqa: F821
            ask("Page.addScriptToEvaluateOnNewDocument", source=WATCH)        # noqa: F821
        ask("Page.navigate", url=URL)
        ask("Runtime.evaluate", expression="1")
        if KIND == "probe":        # noqa: F821
            out["offers"] = json.loads(ask("Runtime.evaluate", expression=OFFERS, returnByValue=True)["result"]["value"])
        else:
            end = time.monotonic() + LOAD_S
            while not state["loaded"] and time.monotonic() < end:
                rest(min(1.0, end - time.monotonic()), lambda: state["loaded"])
                if not light and not state["loaded"]:
                    ask("Runtime.evaluate", expression="1")          # a page that hangs while it loads is known by this at once
            rest(REST_S)
            got = json.loads(ask("Runtime.evaluate", expression=SEEN, returnByValue=True)["result"].get("value") or "{}")
            out["empty"], out["asks"] = got.get("seen") is False, got.get("asks", [])
            if not light and not WATCH:        # noqa: F821
                for r in json.loads(ask("Runtime.evaluate", expression=CANVAS, returnByValue=True)["result"].get("value") or "[]"):
                    if plain(base64.b64decode(ask("Page.captureScreenshot", clip={**r, "scale": min(1, 120 / r["width"])})["data"])):
                        remarks.append("plain")
    except Hangs:
        out["hangs"] = True
        if not light:
            state["stands"] = []
            send("Debugger.pause")
            rest(2, lambda: state["stands"])
    except Slow:
        out["slow"] = "drawing" if 2 * worked("drawing") > worked() else "workers"
except (Gone, OSError, KeyError, ValueError) as exc:
    print("the browser failed:", repr(exc), file=sys.stderr)
    browser.kill()
    sys.exit(3)
own, base = {URL, "about:blank"}, URL[:URL.index("/", 8) + 1]
asks = [a[len(base):] if a.startswith(base) else a for a in out["asks"] + [a for a in asked if a.split("#")[0].split("?")[0] not in own and a != base + "favicon.ico"]]
print(json.dumps({**out, "program": program, "errors": errors, "notes": notes, "touched": touched, "asks": asks[:100], "where": state["stands"] or [], "said": said_, "lacks": sorted(set(lacks)), "remarks": list(dict.fromkeys(remarks))[:5]}))
sys.stdout.flush()
browser.kill()
