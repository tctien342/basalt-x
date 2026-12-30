"""Where files for a user go that an answer cannot hold (serve/workspace.py `send`): a bucket of an S3 server, such as MinIO, AWS or R2. A file is put there under a name nobody
can guess, and the user gets a signed link that ends after some days. The bucket stays private, and nobody has to reach this server. The two keys are the owner's
environment variables (serve/tool_env.py); the rest of the settings lies in the file of the tools. The server never deletes what it stored: the bucket's lifecycle does.

With `days` 0 the link never ends: it is not signed, since S3 signs for 7 days at most, so the bucket has to let anybody read a file whose name they know, and should not list its files.

The user's browser opens `public`, the server puts files to `endpoint`; they differ when the storage has another address from outside. A link is signed for the host in it, so a
proxy between must pass the Host on. Signature: AWS Signature Version 4, path style. Stdlib only."""
from __future__ import annotations

import contextlib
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
DAYS_MAX = 7                                # the longest a signed link may live; 0: a plain link, which never ends
SECONDS = 30.0                              # without a byte
_KEPT = re.compile(r"(?:[A-Za-z0-9_-]+/)*\d{8}/[0-9a-f]{32}/(?!\.\.?$)[A-Za-z0-9._-]+")      # what `_put` names a file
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
    if type(doc["days"]) is not int or not 0 <= doc["days"] <= DAYS_MAX:
        wrong["days"] = f"1 to {DAYS_MAX}, or 0 for links that never end"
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
            status, why = 0, str(exc)
        deleted = True
        try:
            deleted = self._send(doc, "DELETE", path, hashlib.sha256(b"").hexdigest())[0] in (200, 204)
        except RuntimeError:
            deleted = False
        if not doc["days"] and status in (401, 403):
            raise Invalid({"days": "links that never end need a bucket whose files anybody may read (s3:GetObject), and this one refuses"})
        return {"link": why is None, "why": why, "deleted": deleted, "listed": not doc["days"] and self._listed(doc)}

    def _listed(self, doc: dict) -> bool:
        """Whether anybody can list the bucket, and so find every file in it."""
        try:
            return self._ask("GET", f"{doc['endpoint']}/{doc['bucket']}?list-type=2&max-keys=1")[0] == 200
        except RuntimeError:
            return False

    def put(self, name: str, file, size: int) -> tuple[str, int]:
        """(a link to the file for the user, for how many days; 0: it never ends)."""
        doc = self.kept()
        if doc is None or not self.ready():
            raise ValueError("no file storage is set up")
        if size > MOST:
            raise ValueError(f"{name}: at most {MOST >> 20} MiB can be given")
        try:
            return self._put(doc, name, file, size)[1], doc["days"]
        except RuntimeError as exc:
            raise ValueError(f"the file storage failed: {exc}") from None

    def lasting(self) -> bool:
        """Files can be stored, and their links never end: a conversation can hold them in the place of the files."""
        return self.ready() and not self.kept()["days"]

    @staticmethod
    def _path(doc: dict, link: str) -> str | None:
        """Where the file of a link of this storage lies in it; None for any other address, which nobody asked the server to open."""
        base = f"{doc['public'] or doc['endpoint']}/{doc['bucket']}/"
        return f"/{doc['bucket']}/{link[len(base):]}" if link.startswith(base) and _KEPT.fullmatch(link[len(base):]) else None

    @contextlib.contextmanager
    def opened(self, link, most: int):
        """(bytes, read(n)) of the file of a link that this storage gave out, also of a signed one that has ended: the server asks with its own keys. KeyError for any other address
        and for a file that is gone, ValueError for one of more than `most` bytes, RuntimeError when the storage fails."""
        doc = self.kept() if self.ready() else None
        path = self._path(doc, re.split(r"[?#]", link)[0]) if doc and isinstance(link, str) else None
        if path is None:
            raise KeyError("this is not a file of the file storage")
        with self._answer("GET", doc["endpoint"] + path, None, self._heads(doc, "GET", path, hashlib.sha256(b"").hexdigest())) as got:
            if got.status == 404:
                raise KeyError("the file is not in the storage any more")
            if got.status != 200 or got.length is None:
                raise RuntimeError(_failed(got.status, got.read(2000)) if got.status != 200 else "the storage does not say how large the file is")
            if got.length > most:
                raise ValueError(f"the file has {got.length / (1 << 20):.1f} MiB, more than the {most >> 20} MiB that can be read here")
            yield got.length, got.read

    def reader(self, link: str, most: int):
        """What reads the file of a lasting link of this storage; None for any other address."""
        doc = self.kept() if self.lasting() else None
        path = self._path(doc, link) if doc else None
        if path is None:
            return None

        def read() -> bytes:
            try:
                status, body = self._send(doc, "GET", path, hashlib.sha256(b"").hexdigest(), most=most + 1)
            except RuntimeError as exc:
                raise ValueError(f"the file storage failed: {exc}") from None
            if status != 200 or len(body) > most:
                raise ValueError(_failed(status, body[:2000]) if status != 200 else "a stored file is too large")
            return body
        return read

    def _put(self, doc: dict, name: str, file, size: int) -> tuple[str, str]:
        plain = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._") or "file"
        path = "/".join(["", doc["bucket"], *([doc["prefix"]] if doc["prefix"] else []), time.strftime("%Y%m%d", time.gmtime(self.clock())), secrets.token_hex(16), plain[-100:]])
        sha = hashlib.sha256()
        while part := file.read(1 << 20):
            sha.update(part)
        file.seek(0)
        saved_as = f"attachment; filename*=UTF-8''{quote(name, safe='')}"
        status, body = self._send(doc, "PUT", path, sha.hexdigest(), file, size, {"content-type": mimetypes.guess_type(plain)[0] or "application/octet-stream", **({} if doc["days"] else {"content-disposition": saved_as})})
        if status not in (200, 201, 204):
            raise RuntimeError(_failed(status, body))
        base = doc["public"] or doc["endpoint"]
        if not doc["days"]:
            return path, base + path
        return path, signed_link(base, path, self.value(doc["access"]), self.value(doc["secret"]), doc["region"], doc["days"] * 86400, self._now(), {"response-content-disposition": saved_as})

    def _now(self) -> str:
        return time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(self.clock()))

    def _heads(self, doc: dict, method: str, path: str, sha: str, size: int = 0, more: dict | None = None) -> dict:
        return {**signed_headers(method, urlsplit(doc["endpoint"]).netloc, path, self.value(doc["access"]), self.value(doc["secret"]), doc["region"], sha, self._now(), more), "content-length": str(size)}

    def _send(self, doc: dict, method: str, path: str, sha: str, body=None, size: int = 0, more: dict | None = None, most: int = 64 << 10) -> tuple[int, bytes]:
        return self._ask(method, doc["endpoint"] + path, body, self._heads(doc, method, path, sha, size, more), most)

    @classmethod
    def _ask(cls, method: str, url: str, body=None, heads: dict | None = None, most: int = 64 << 10) -> tuple[int, bytes]:
        with cls._answer(method, url, body, heads) as got:
            return got.status, got.read(most)

    @staticmethod
    @contextlib.contextmanager
    def _answer(method: str, url: str, body=None, heads: dict | None = None):
        """What the storage answers, to be read. No other address is followed. RuntimeError when it does not answer or stops."""
        at = urlsplit(url)
        line = (http.client.HTTPSConnection if at.scheme == "https" else http.client.HTTPConnection)(at.netloc, timeout=SECONDS)
        try:
            line.request(method, at.path + (f"?{at.query}" if at.query else ""), body, heads or {})
            yield line.getresponse()
        except (OSError, http.client.HTTPException) as exc:
            raise RuntimeError(f"{at.netloc} does not answer: {str(exc)[:120] or type(exc).__name__}") from None
        finally:
            line.close()


def kept_text(doc: dict | None) -> str | None:
    return None if doc is None else json.dumps(doc)
