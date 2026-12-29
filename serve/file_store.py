"""Where files for a user go that an answer cannot hold (serve/workspace.py `send`): a bucket of an S3 server, such as MinIO, AWS or R2. A file is put there under a name nobody
can guess, and the user gets a signed link that ends after some days. The bucket stays private, and nobody has to reach this server. The two keys are the owner's
environment variables (serve/tool_env.py); the rest of the settings lies in the file of the tools. The server never deletes what it stored: the bucket's lifecycle does.

The user's browser opens `public`, the server puts files to `endpoint`; they differ when the storage has another address from outside. A link is signed for the host in it, so a
proxy between must pass the Host on. Signature: AWS Signature Version 4, path style. Stdlib only."""
from __future__ import annotations

import hashlib
import hmac
import http.client
import json
import mimetypes
import re
import secrets
import time
from io import BytesIO
from urllib.parse import quote, urlsplit

from serve.tool_env import NAME
from serve.train.store import Invalid

FIELDS = ("endpoint", "public", "bucket", "region", "prefix", "days", "access", "secret")
MOST = 512 << 20                            # bytes of one file
DAYS_MAX = 7                                # the longest a signed link may live
SECONDS = 30.0                              # without a byte
_BUCKET = re.compile(r"[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]")
_PREFIX = re.compile(r"(?:[A-Za-z0-9_-]+/)*[A-Za-z0-9_-]+")


def checked(spec: dict) -> dict:
    wrong = {k: "unknown field" for k in set(spec) - set(FIELDS)}
    doc = {"endpoint": None, "public": "", "bucket": None, "region": "us-east-1", "prefix": "", "days": DAYS_MAX, "access": None, "secret": None, **{k: spec[k] for k in FIELDS if k in spec}}
    for k in ("endpoint", "public"):
        if k == "public" and doc[k] == "":
            continue
        try:
            at = urlsplit(doc[k] if isinstance(doc[k], str) else "")
            good = at.scheme in ("http", "https") and at.hostname and at.port != 0 and at.path in ("", "/") and not (at.query or at.fragment or at.username) and re.fullmatch(r"[A-Za-z0-9.:\[\]-]+", at.netloc)
        except ValueError:
            good = False
        if good:
            doc[k] = f"{at.scheme}://{at.netloc}"
        else:
            wrong[k] = "an address such as http://192.168.1.10:9000, without a path"
    if not isinstance(doc["bucket"], str) or not _BUCKET.fullmatch(doc["bucket"]):
        wrong["bucket"] = "the name of a bucket: 3 to 63 small letters, digits, - and ."
    if not isinstance(doc["region"], str) or not re.fullmatch(r"[a-z0-9-]{1,40}", doc["region"]):
        wrong["region"] = "such as us-east-1, which MinIO takes, or auto"
    if not isinstance(doc["prefix"], str) or doc["prefix"] and not _PREFIX.fullmatch(doc["prefix"]) or len(doc["prefix"]) > 100:
        wrong["prefix"] = "folders of letters, digits, _ and -, such as basalt/files"
    if type(doc["days"]) is not int or not 1 <= doc["days"] <= DAYS_MAX:
        wrong["days"] = f"1 to {DAYS_MAX}"
    for k in ("access", "secret"):
        if not isinstance(doc[k], str) or not NAME.fullmatch(doc[k]):
            wrong[k] = "the name of a variable under Environment"
    if wrong:
        raise Invalid(wrong)
    return doc


def _hmac(key: bytes, text: str) -> bytes:
    return hmac.new(key, text.encode(), hashlib.sha256).digest()


def signature(secret: str, region: str, at: str, request: str) -> str:
    """Of a canonical request, at `at` (20130524T000000Z)."""
    key = _hmac(_hmac(_hmac(_hmac(b"AWS4" + secret.encode(), at[:8]), region), "s3"), "aws4_request")
    return _hmac(key, f"AWS4-HMAC-SHA256\n{at}\n{at[:8]}/{region}/s3/aws4_request\n{hashlib.sha256(request.encode()).hexdigest()}").hex()


def signed_link(base: str, path: str, access: str, secret: str, region: str, seconds: int, at: str, query: dict | None = None) -> str:
    """A link that anybody can open until it ends."""
    asked = {**(query or {}), "X-Amz-Algorithm": "AWS4-HMAC-SHA256", "X-Amz-Credential": f"{access}/{at[:8]}/{region}/s3/aws4_request", "X-Amz-Date": at, "X-Amz-Expires": str(seconds), "X-Amz-SignedHeaders": "host"}
    words = "&".join(sorted(f"{quote(k, safe='')}={quote(v, safe='')}" for k, v in asked.items()))
    path = quote(path, safe="/-_.~")
    return f"{base}{path}?{words}&X-Amz-Signature={signature(secret, region, at, f'GET{chr(10)}{path}{chr(10)}{words}{chr(10)}host:{urlsplit(base).netloc}{chr(10)}{chr(10)}host{chr(10)}UNSIGNED-PAYLOAD')}"


def signed_headers(method: str, host: str, path: str, access: str, secret: str, region: str, body_sha256: str, at: str, more: dict | None = None) -> dict:
    """The headers of a request with `more` of them; `path` as it goes out."""
    heads = {"host": host, "x-amz-content-sha256": body_sha256, "x-amz-date": at, **(more or {})}
    names = ";".join(sorted(heads))
    request = "\n".join([method, path, "", *(f"{k}:{heads[k]}" for k in sorted(heads)), "", names, body_sha256])
    return {**heads, "Authorization": f"AWS4-HMAC-SHA256 Credential={access}/{at[:8]}/{region}/s3/aws4_request,SignedHeaders={names},Signature={signature(secret, region, at, request)}"}


def _failed(status: int, body: bytes) -> str:
    text = body.decode("utf-8", "replace")
    said = [m[1] for tag in ("Code", "Message") if (m := re.search(rf"<{tag}>([^<]*)</{tag}>", text))]
    return f"the storage answered {status}" + (f": {': '.join(said)}"[:200] if said else "")


class FileStore:
    """`kept()`: the settings or None; `keep(doc)`; `value(name)`: that of a variable or None."""

    def __init__(self, kept, keep, value, clock=time.time):
        self.kept, self._keep, self.value, self.clock = kept, keep, value, clock

    def ready(self) -> bool:
        doc = self.kept()
        return doc is not None and all(self.value(doc[k]) for k in ("access", "secret"))

    def state(self) -> dict:
        doc = self.kept()
        return {"storage": doc and {**doc, "missing": [doc[k] for k in ("access", "secret") if not self.value(doc[k])]}, "limits": {"days": DAYS_MAX, "bytes": MOST}}

    def save(self, spec: dict) -> dict:
        """Kept only when a file can be put there; {"endpoint": null} forgets it."""
        if spec == {"endpoint": None}:
            self._keep(None)
            return self.state()
        doc = checked(spec)
        if gone := {k: f"there is no variable {doc[k]} under Environment" for k in ("access", "secret") if not self.value(doc[k])}:
            raise Invalid(gone)
        tried = self._try(doc)
        self._keep({**doc, "tested": self.clock()})
        return {**self.state(), "tried": tried}

    def test(self, _=None) -> dict:
        doc = self.kept()
        if doc is None or not self.ready():
            raise ValueError("no file storage is set up")
        return {**self.state(), "tried": self._try(doc)}

    def _try(self, doc: dict) -> dict:
        """Puts a small file, opens its link as a user would, and takes it away again. RuntimeError when it cannot be put."""
        text = b"basalt"
        path, link = self._put(doc, "test.txt", BytesIO(text), len(text))
        why = None
        try:
            status, body = self._ask("GET", link)
            if status != 200 or body != text:
                why = _failed(status, body)
        except RuntimeError as exc:
            why = str(exc)
        deleted = True
        try:
            deleted = self._send(doc, "DELETE", path, hashlib.sha256(b"").hexdigest())[0] in (200, 204)
        except RuntimeError:
            deleted = False
        return {"link": why is None, "why": why, "deleted": deleted}

    def put(self, name: str, file, size: int) -> tuple[str, int]:
        """(a link to the file for the user, for how many days)."""
        doc = self.kept()
        if doc is None or not self.ready():
            raise ValueError("no file storage is set up")
        if size > MOST:
            raise ValueError(f"{name}: at most {MOST >> 20} MiB can be given")
        try:
            return self._put(doc, name, file, size)[1], doc["days"]
        except RuntimeError as exc:
            raise ValueError(f"the file storage failed: {exc}") from None

    def _put(self, doc: dict, name: str, file, size: int) -> tuple[str, str]:
        plain = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._") or "file"
        path = "/".join(["", doc["bucket"], *([doc["prefix"]] if doc["prefix"] else []), time.strftime("%Y%m%d", time.gmtime(self.clock())), secrets.token_hex(16), plain[-100:]])
        sha = hashlib.sha256()
        while part := file.read(1 << 20):
            sha.update(part)
        file.seek(0)
        status, body = self._send(doc, "PUT", path, sha.hexdigest(), file, size, {"content-type": mimetypes.guess_type(plain)[0] or "application/octet-stream"})
        if status not in (200, 201, 204):
            raise RuntimeError(_failed(status, body))
        shown = {"response-content-disposition": f"attachment; filename*=UTF-8''{quote(name, safe='')}"}
        return path, signed_link(doc["public"] or doc["endpoint"], path, self.value(doc["access"]), self.value(doc["secret"]), doc["region"], doc["days"] * 86400, self._now(), shown)

    def _now(self) -> str:
        return time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(self.clock()))

    def _send(self, doc: dict, method: str, path: str, sha: str, body=None, size: int = 0, more: dict | None = None) -> tuple[int, bytes]:
        heads = signed_headers(method, urlsplit(doc["endpoint"]).netloc, path, self.value(doc["access"]), self.value(doc["secret"]), doc["region"], sha, self._now(), more)
        return self._ask(method, doc["endpoint"] + path, body, {**heads, "content-length": str(size)})

    @staticmethod
    def _ask(method: str, url: str, body=None, heads: dict | None = None) -> tuple[int, bytes]:
        at = urlsplit(url)
        line = (http.client.HTTPSConnection if at.scheme == "https" else http.client.HTTPConnection)(at.netloc, timeout=SECONDS)
        try:
            line.request(method, at.path + (f"?{at.query}" if at.query else ""), body, heads or {})
            got = line.getresponse()
            return got.status, got.read(64 << 10)
        except (OSError, http.client.HTTPException) as exc:
            raise RuntimeError(f"{at.netloc} does not answer: {str(exc)[:120] or type(exc).__name__}") from None
        finally:
            line.close()


def kept_text(doc: dict | None) -> str | None:
    return None if doc is None else json.dumps(doc)
