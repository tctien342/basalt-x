"""Closer looks at a picture of the conversation (`internal_view_image`, serve/system_tools.py): cells of a grid laid over it, or one area, cut from the picture as it was
sent and enlarged. The encoder gives a picture a bounded number of tokens, so a small text in a large one is lost until its area is looked at alone. Needs Pillow."""
from __future__ import annotations

import io
import re

GRID_MAX, SHOTS_MAX = 6, 4              # columns and rows; pictures one call gives
OVERLAP = 0.06                          # of a cell, on each side: nothing on a line of the grid is cut in two
SIDE, GROW = 1024, 4                    # pixels of a cut's longer side, and how much it may be enlarged for that
SCALE = 1000                            # an area is given in thousandths of the picture


def cells(grid, wanted) -> list[tuple[str, tuple[float, float, float, float]]]:
    """The cells of `grid` ("3x2": columns by rows) named in `wanted` ("B2": column B, row 2), all when it names none: (name, box in 0..1)."""
    m = re.fullmatch(r"([1-9])\s*[xX×]\s*([1-9])", grid) if isinstance(grid, str) else None
    if not m or max(cols := int(m[1]), rows := int(m[2])) > GRID_MAX:
        raise ValueError(f'grid is columns x rows like "3x2", at most {GRID_MAX}x{GRID_MAX}')
    names = [f"{chr(65 + c)}{r + 1}" for r in range(rows) for c in range(cols)]
    if wanted is None:
        wanted = names
    if isinstance(wanted, str):
        wanted = [wanted]
    if not isinstance(wanted, list) or not wanted or any(w not in names for w in wanted):
        raise ValueError(f"cells are names from {names[0]} (top left) to {names[-1]} (bottom right)")
    if len(wanted) > SHOTS_MAX:
        raise ValueError(f"at most {SHOTS_MAX} cells in one call: name them in cells")
    out = []
    for name in dict.fromkeys(wanted):
        c, r = ord(name[0]) - 65, int(name[1:]) - 1
        out.append((name, (max(0.0, (c - OVERLAP) / cols), max(0.0, (r - OVERLAP) / rows), min(1.0, (c + 1 + OVERLAP) / cols), min(1.0, (r + 1 + OVERLAP) / rows))))
    return out


def area(box) -> tuple[str, tuple[float, float, float, float]]:
    if not isinstance(box, list) or len(box) != 4 or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v <= SCALE for v in box) \
            or box[2] - box[0] < 5 or box[3] - box[1] < 5:
        raise ValueError(f"box is [left, top, right, bottom], each 0 to {SCALE} of the picture's width or height")
    return "area", tuple(v / SCALE for v in box)


def look(pictures: list[bytes], args: dict) -> dict:
    """{"views": [{"cell", "box"}], "size", "images": [PNG]} for a call's arguments."""
    from PIL import Image
    if set(args) - {"image", "grid", "cells", "box"}:
        raise ValueError("its fields are image, grid, cells and box")
    if not pictures:
        raise ValueError("there is no picture in this conversation")
    number = args.get("image", len(pictures))
    if type(number) is not int or not 1 <= number <= len(pictures):
        raise ValueError(f"image is a number from 1 to {len(pictures)}, in the order the pictures were sent")
    if ("box" in args) == ("grid" in args) or ("cells" in args and "box" in args):
        raise ValueError("give either grid (with cells) or box")
    chosen = [area(args["box"])] if "box" in args else cells(args["grid"], args.get("cells"))
    try:
        with Image.open(io.BytesIO(pictures[number - 1])) as im:
            whole = im.convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError):
        raise ValueError("the picture could not be read") from None
    w, h = whole.size
    images, views = [], []
    for name, (x0, y0, x1, y1) in chosen:
        px = (int(x0 * w), int(y0 * h), max(int(x0 * w) + 1, round(x1 * w)), max(int(y0 * h) + 1, round(y1 * h)))
        cut = whole.crop(px)
        by = min(GROW, SIDE / max(cut.size))
        cut = cut.resize((max(32, round(cut.width * by)), max(32, round(cut.height * by))), Image.Resampling.LANCZOS)
        out = io.BytesIO()
        cut.save(out, format="PNG", compress_level=1)
        images.append(out.getvalue())
        views.append({"view": name, "box": [round(v * SCALE) for v in (x0, y0, x1, y1)], "pixels": [px[2] - px[0], px[3] - px[1]]})
    return {"image": number, "size": [w, h], "views": views, "note": "the views follow as pictures, in this order", "images": images,
            "summary": f"picture {number}: {', '.join(v['view'] if v['view'] != 'area' else 'area ' + '-'.join(map(str, v['box'])) for v in views)}"}
