# Runs inside the jail (serve/sandbox.py BrowserSandbox) with PAGE, KIND, PROGRAM and WATCH set in front of it by check.py. It serves the page on the jail's own loopback, opens it in a headless
# browser that speaks CDP (Lightpanda, or chrome-headless-shell), waits and prints what happened:
#   {"program", "errors": [{"text", "line", "column", "compile": a script that cannot be read at all}], "asks": [addresses that are not the page], "empty", "hangs", "notes": how many console errors}
# WATCH (gaps.py, else None) is a script for the page to begin with; then "touched" has what it said of the page, and the rest is not the page's own doing.
# KIND "probe": {"program", "offers": what the browser has}, for gaps.py. An exit other than 0 is a fault of the check, not of the page.
import base64
import glob
import http.server
import json
import os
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
HANGS_CPU_S = 6.0                                    # so much work without an answer: the page hangs. The browser's CPU time, not the clock: this machine may be busy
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
browser = subprocess.Popen(
    [PROGRAM, "serve", "--host", "127.0.0.1", "--port", str(CDP)] if light else        # noqa: F821
    [PROGRAM, "--no-sandbox", f"--remote-debugging-port={CDP}", "--user-data-dir=/tmp/profile", "--disable-gpu", "--enable-unsafe-swiftshader", "--disable-dev-shm-usage", "--no-first-run",        # noqa: F821  (the jail is the sandbox)
     "--disable-background-networking", "--disable-component-update", "--disable-extensions", "--mute-audio", "--autoplay-policy=no-user-gesture-required", "--window-size=1280,800", "--lang=en-US", "about:blank"],
    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env={"HOME": "/tmp", "PATH": "/usr/bin", "LANG": "C.UTF-8", "LIGHTPANDA_DISABLE_TELEMETRY": "true"})


# -- a WebSocket client, as much of it as CDP needs --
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


errors, notes, count, session, begun, answers, touched, state = [], 0, 0, None, b"", {}, [], {"loaded": False, "dialogs": 0}


def send(method, own=True, **params):
    global count
    count += 1
    frame(json.dumps({"id": count, "method": method, "params": params, **({"sessionId": session} if own and session else {})}).encode())
    return count


def worked():
    """CPU seconds of the browser's processes."""
    ticks = 0
    for path in glob.glob("/proc/[0-9]*/stat"):
        try:
            if int(path.split("/")[2]) not in (1, os.getpid()):
                f = open(path).read().rpartition(")")[2].split()
                ticks += int(f[11]) + int(f[12])
        except OSError:
            pass
    return ticks / os.sysconf("SC_CLK_TCK")


def heard(m):
    global notes
    p, method = m.get("params") or {}, m.get("method")
    if "id" in m:
        answers[m["id"]] = m
    elif method == "Network.requestWillBeSent":
        asked.append(p["request"]["url"])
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
        if "ResizeObserver loop" not in text and len(errors) < 20 and not any(e["text"] == text[:600] for e in errors):
            errors.append({"text": text[:600], "line": at[0], "column": at[1], "compile": said.startswith("SyntaxError:") and not frames_ and "\n    at " not in whole and "Failed to execute" not in said})
    elif method == "Runtime.consoleAPICalled" and p.get("type") == "error":
        notes += 1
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
    if select.select([sock], [], [], max(0.0, seconds))[0]:
        if not (data := sock.recv(1 << 16)):
            raise Gone("it closed the connection")
        buffer += data
        for m in frames():
            heard(json.loads(m))


def ask(method, own=True, must=True, **params):
    """The answer. A page that works on and on without one hangs."""
    ident, began, looked = send(method, own, **params), worked(), time.monotonic()
    while ident not in answers:
        listen(0.25)
        if own and session and time.monotonic() - looked > 1:
            looked = time.monotonic()
            if worked() - began > HANGS_CPU_S:
                raise Hangs
    if "error" in answers[ident] and must:
        raise Gone(f"{method}: {answers[ident]['error'].get('message')}")
    return answers.pop(ident).get("result") or {}


def rest(seconds, until=lambda: False):
    end = time.monotonic() + seconds
    while time.monotonic() < end and not until():
        listen(min(0.25, end - time.monotonic()))


out = {"empty": False, "hangs": False, "asks": []}
try:
    sock, buffer, program = connect()
    target = ask("Target.createTarget", False, url="about:blank")["targetId"]
    session = ask("Target.attachToTarget", False, targetId=target, flatten=True)["sessionId"]
    ask("Page.enable")
    ask("Runtime.enable")
    for domain in ("Network", "Inspector"):
        ask(domain + ".enable", must=False)
    try:
        if WATCH:        # noqa: F821
            ask("Page.addScriptToEvaluateOnNewDocument", source=WATCH)        # noqa: F821
        ask("Page.navigate", url=URL)
        ask("Runtime.evaluate", expression="1")
        if KIND == "probe":        # noqa: F821
            out["offers"] = json.loads(ask("Runtime.evaluate", expression=OFFERS, returnByValue=True)["result"]["value"])
        else:
            rest(LOAD_S, lambda: state["loaded"])
            rest(REST_S)
            got = json.loads(ask("Runtime.evaluate", expression=SEEN, returnByValue=True)["result"].get("value") or "{}")
            out["empty"], out["asks"] = got.get("seen") is False, got.get("asks", [])
    except Hangs:
        out["hangs"] = True
except (Gone, OSError, KeyError, ValueError) as exc:
    print("the browser failed:", repr(exc), file=sys.stderr)
    browser.kill()
    sys.exit(3)
own, base = {URL, "about:blank"}, URL[:URL.index("/", 8) + 1]
asks = [a[len(base):] if a.startswith(base) else a for a in out["asks"] + [a for a in asked if a.split("#")[0].split("?")[0] not in own and a != base + "favicon.ico"]]
print(json.dumps({**out, "program": program, "errors": errors, "notes": notes, "touched": touched, "asks": asks[:100]}))
sys.stdout.flush()
browser.kill()
