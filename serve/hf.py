"""The owner's Hugging Face token (`hf-token`) and the one way the server sends it: as an Authorization header to
https://huggingface.co only. A redirect to another host (the download CDN) goes without it. `serve/tokens.py`
keeps it. Stdlib only."""
from __future__ import annotations

import urllib.error
import urllib.request
from urllib.parse import urlsplit

HOST = "huggingface.co"
AGENT = "basalt"
_source = lambda: None          # the server sets it (serve/tokens.py); no token without it


def set_token_source(fn) -> None:
    global _source
    _source = fn


def is_hub(url: str) -> bool:
    parts = urlsplit(url)
    return parts.scheme == "https" and parts.netloc.lower() == HOST


def token_for(url: str) -> str | None:
    """The token to send with `url`, None for any address but the hub's."""
    return (_source() or None) if is_hub(url) else None


class _Redirect(urllib.request.HTTPRedirectHandler):
    """urllib never copies an "unredirected" header to the next request; the hub's own redirects get it again."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None:
            new.remove_header("Authorization")
            auth = req.get_header("Authorization")
            if auth and is_hub(newurl):
                new.add_unredirected_header("Authorization", auth)
        return new


_opener = urllib.request.build_opener(_Redirect)


def urlopen(url: str, *, headers: dict | None = None, timeout: float = 30.0, token: str | None = None):
    """GET `url`; the token goes along only when `url` is on the hub. `token`: instead of the stored one (the check)."""
    req = urllib.request.Request(url, headers={"User-Agent": AGENT, **(headers or {})})
    token = token or token_for(url)
    if token and is_hub(url):
        req.add_unredirected_header("Authorization", f"Bearer {token}")
    return _opener.open(req, timeout=timeout)


def check(token: str) -> tuple[bool, dict]:
    """(whether the hub takes the token, {}); it is asked who the token belongs to, and the answer is not kept."""
    try:
        with urlopen(f"https://{HOST}/api/whoami-v2", token=token, timeout=15) as r:
            r.read()
        return True, {}
    except urllib.error.HTTPError as e:
        if e.code not in (401, 403):
            raise RuntimeError(f"Hugging Face answered HTTP {e.code}") from None
        return False, {}
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise RuntimeError(f"Hugging Face could not be reached: {str(getattr(e, 'reason', e))[:120]}") from None
