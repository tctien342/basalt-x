"""A YouTube video as text for the web tools (serve/web_tools.py): title, channel, description and transcript. The watch page holds no transcript for a reader without a
browser, so the player's own interface is asked, once for the video and once for one caption track. Only for a video that somebody asked for by its address: never for the
knowledge sources, whose reader keeps to robots.txt. No account, no cookie; only www.youtube.com is asked. Stdlib only."""
from __future__ import annotations

import http.client
import json
import re
import ssl
from urllib.parse import parse_qs, urlsplit

from serve.knowledge.web import WebError

HOST = "www.youtube.com"
HOSTS = {HOST, "youtube.com", "m.youtube.com", "music.youtube.com"}
CLIENT = {"clientName": "ANDROID", "clientVersion": "20.10.38", "androidSdkVersion": 30, "hl": "en"}
SECONDS, BYTES = 15, 8 << 20
BLOCK_S = 30                # of speech in one paragraph, which begins with its time


def video_of(url: str) -> str | None:
    """The id of the video at this address, None for any other page."""
    at = urlsplit(url)
    parts = [p for p in at.path.split("/") if p]
    if at.hostname == "youtu.be":
        got = parts[0] if parts else ""
    elif at.hostname in HOSTS and parts[:1] == ["watch"]:
        got = parse_qs(at.query).get("v", [""])[0]
    elif at.hostname in HOSTS and len(parts) > 1 and parts[0] in ("shorts", "live", "embed"):
        got = parts[1]
    else:
        return None
    return got if re.fullmatch(r"[\w-]{11}", got) else None


def _ask(path: str, body: dict | None = None) -> dict:
    conn = http.client.HTTPSConnection(HOST, timeout=SECONDS, context=ssl.create_default_context())
    try:
        conn.request("POST" if body else "GET", path, json.dumps(body) if body else None, {"Content-Type": "application/json"} if body else {})
        reply = conn.getresponse()
        data = reply.read(BYTES + 1)
    except (OSError, http.client.HTTPException) as exc:
        raise WebError(f"YouTube does not answer: {type(exc).__name__}") from None
    finally:
        conn.close()
    if reply.status != 200:
        raise WebError(f"YouTube answers HTTP {reply.status}", reply.status)
    try:
        got = json.loads(data)
    except ValueError:
        got = None
    if not isinstance(got, dict):
        raise WebError("YouTube's answer could not be read")
    return got


def clock(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    return f"{m // 60}:{m % 60:02}:{s:02}" if m >= 60 else f"{m}:{s:02}"


def transcript(events: list) -> str:
    """The caption events as paragraphs of about BLOCK_S seconds, each behind its time."""
    out, begun = [], None
    for e in events:
        said = " ".join("".join(s.get("utf8", "") for s in e.get("segs") or []).split())
        at = (e.get("tStartMs") or 0) / 1000
        if not said:
            continue
        if begun is None or at - begun >= BLOCK_S:
            begun = at
            out.append(f"[{clock(at)}] {said}")
        else:
            out[-1] += " " + said
    return "\n\n".join(out)


def _track(player: dict) -> dict | None:
    """The captions to read: those a person wrote before the automatic ones, in the language that is spoken when that is known, else English, else the first."""
    got = ((player.get("captions") or {}).get("playerCaptionsTracklistRenderer") or {}).get("captionTracks") or []
    tracks = [t for t in got if urlsplit(t.get("baseUrl") or "").hostname == HOST]
    lang = lambda t: (t.get("languageCode") or "").split("-")[0]
    spoken = next((lang(t) for t in tracks if t.get("kind") == "asr"), None)
    return min(tracks, key=lambda t: (lang(t) != spoken if spoken else lang(t) != "en", t.get("kind") == "asr"), default=None)


def read(video: str, ask=_ask) -> dict:
    """{"title", "text"} of the video. WebError when there is none to read."""
    player = ask("/youtubei/v1/player?prettyPrint=false", {"context": {"client": CLIENT}, "videoId": video})
    about, state = player.get("videoDetails") or {}, player.get("playabilityStatus") or {}
    if not about.get("title"):
        raise WebError(f"YouTube does not show this video: {str(state.get('reason') or state.get('status') or 'no reason given')[:160]}")
    text, track = "", _track(player)
    if track:
        at = urlsplit(track["baseUrl"])
        text = transcript(ask(f"{at.path}?{re.sub(r'&fmt=[^&]*', '', at.query)}&fmt=json3").get("events") or [])
    how = f"Transcript ({track.get('languageCode')}{', automatic' if track.get('kind') == 'asr' else ''}):" if text else "This video has no transcript."
    head = f"YouTube video by {about.get('author') or 'an unknown channel'}, {clock(int(about.get('lengthSeconds') or 0))} long"
    return {"title": about["title"], "text": "\n\n".join(filter(None, (head, "Description:\n" + about["shortDescription"] if about.get("shortDescription") else "", how, text)))}
