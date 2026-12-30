"""What the console shows of a stored file that a browser cannot show by itself (serve/file_store.py; `POST /v1/tools/storage/page` and `/text`): a page of a PDF as a picture, by the
installed poppler, and the text of a Word, Excel or PowerPoint file. The page may show no frames from anywhere (ui/index.html), and phones have no viewer for a PDF inside a page."""
from __future__ import annotations

import base64
import re
import subprocess
import threading
from collections import OrderedDict

MOST = 64 << 20                 # bytes of a file that is read whole
KEPT = 2                        # PDFs in RAM, as each page is asked for by itself
SIDE = 2200                     # pixels of a page's longer side
SECONDS = 30                    # for one page
TEXT = 200_000                  # characters that are shown

_kept: OrderedDict[str, bytes] = OrderedDict()
_reads = threading.Lock()
_draws = threading.Semaphore(2)


def _whole(files, link: str, keep: bool = False) -> bytes:
    with _reads:
        data = _kept.pop(link, None) if isinstance(link, str) else None
        if data is None:
            with files.opened(link, MOST) as (size, read):
                data = read(size)
        if keep:
            _kept[link] = data
            while len(_kept) > KEPT:
                _kept.popitem(last=False)
    return data


def _run(data: bytes, program: str, *args: str) -> bytes:
    try:
        with _draws:
            done = subprocess.run(["nice", program, *args, "-"], input=data, capture_output=True, timeout=SECONDS)
    except FileNotFoundError:
        raise ValueError("this server has no program that draws PDF files (poppler-utils)") from None
    except subprocess.TimeoutExpired:
        raise ValueError("the page takes too long to draw") from None
    if done.returncode == 127:                      # nice did not find it
        raise ValueError("this server has no program that draws PDF files (poppler-utils)")
    if done.returncode or not done.stdout:
        raise ValueError("the PDF is protected by a password" if b"password" in done.stderr else "the file cannot be read as a PDF")
    return done.stdout


def page(files, link: str, number) -> dict:
    """{pages: how many, image: page `number` as a data: address}, from 1."""
    if type(number) is not int or number < 1:
        raise ValueError("page: a whole number from 1")
    data = _whole(files, link, keep=True)
    pages = int(m[1]) if (m := re.search(rb"^Pages:\s+(\d+)", _run(data, "pdfinfo"), re.M)) else 0
    if number > pages:
        raise ValueError(f"the PDF has {pages} pages")
    at = str(number)
    image = _run(data, "pdftoppm", "-f", at, "-l", at, "-singlefile", "-scale-to", str(SIDE), "-jpeg", "-jpegopt", "quality=88")
    return {"pages": pages, "image": "data:image/jpeg;base64," + base64.b64encode(image).decode()}


def text(files, link: str) -> dict:
    """{text, cut: whether there is more} of a Word, Excel or PowerPoint file, without its layout."""
    from serve.api.documents import office_text
    whole = office_text(_whole(files, link))
    return {"text": whole[:TEXT], "cut": len(whole) > TEXT}
