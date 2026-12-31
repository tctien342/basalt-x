"""Changes that an alias writes in place of its whole file: blocks of SEARCH, words that stand in the file once, and REPLACE. Forgiven are white space at the ends of lines and one common
indent; nothing else is guessed. Stdlib only."""
from __future__ import annotations

import re

FORM = """Answer with changes only, not with the whole file. A change is one block of this form:
<<<<<<< SEARCH
  color: blu;
=======
  color: blue;
>>>>>>> REPLACE
SEARCH holds words of your file, copied exactly, and enough of them to stand there only once. REPLACE holds what takes their place. Write one block for each place."""
HOW = "Mend only what is listed above and change nothing else. " + FORM
_SEARCH, _DIVIDER, _REPLACE = (re.compile(rf"[ \t]*{mark}[ \t\r]*") for mark in ("<{7} ?SEARCH", "={7}", ">{7} ?REPLACE"))


def blocks(answer: str) -> list[list[str]] | None:
    """The lines between SEARCH and REPLACE of each block; None: one has no end."""
    out, still = [], None
    for line in answer.split("\n"):
        if _SEARCH.fullmatch(line):
            if still is not None:
                return None
            still = []
        elif still is not None and _REPLACE.fullmatch(line):
            out.append(still)
            still = None
        elif still is not None:
            still.append(line.rstrip())
    return None if still is not None else out


def _spots(file: list[str], search: list[str]) -> list[tuple[int, int, int, int, str, str]]:
    """Where `search` stands: (first line, column, last line, column behind it, an indent that the file has more, one that it has less). At most two: more than one is as bad as many."""
    text, words, out = "\n".join(x.rstrip() for x in file), "\n".join(search), []
    at = text.find(words)
    while at >= 0 and len(out) < 2:
        end, first = at + len(words), text.count("\n", 0, at)
        last = first + len(search) - 1
        out.append((first, at - text.rfind("\n", 0, at) - 1, last, end - text.rfind("\n", 0, end) - 1, "", ""))
        at = text.find(words, at + 1)
    if out:
        return out
    k = next(i for i, x in enumerate(search) if x)              # the whole lines, all moved by one indent
    for i in range(k, len(file) - len(search) + k + 1):
        there, asked = file[i].rstrip(), search[k]
        if there.lstrip() != asked.lstrip():
            continue
        wide = len(there) - len(asked)
        more, less = (there[:wide], "") if wide > 0 else ("", asked[:-wide])
        if all((more + s if s else s) == (less + f if f else f) for s, f in zip(search, (x.rstrip() for x in file[i - k:i - k + len(search)]))):
            out.append((i - k, 0, i - k + len(search) - 1, len(file[i - k + len(search) - 1].rstrip()), more, less))
            if len(out) == 2:
                break
    return out


def patched(file: str, answer: str) -> tuple[str, int, int] | None:
    """(the file with the changes of `answer` in it, how many places changed, how many blocks were left out because their words stand nowhere or more than once); None when nothing changes."""
    changes, lines, places, left_out = blocks(answer), file.split("\n"), 0, 0
    for block in changes or ():
        found = None
        # a file may have such a line of its own: then the words that stand in the file and are the longest are the ones meant
        dividers = [i for i, x in enumerate(block) if _DIVIDER.fullmatch(x)]
        for at in reversed(dividers if len(dividers) < 20 else ()):
            if any(block[:at]) and (found := _spots(lines, block[:at])):
                break
        if not found or len(found) != 1:
            left_out += 1
            continue
        first, column, last, end, more, less = found[0]
        new = [more + x.removeprefix(less) if x else x for x in block[at + 1:]]
        eol = "\r" if lines[first].endswith("\r") else ""
        head, tail = lines[first][:column], lines[last][end:]
        if new:
            put = [*(x + eol for x in (head + new[0], *new[1:])[:-1]), (head if len(new) == 1 else "") + new[-1] + tail]
        else:                                                   # taken away, with its lines when they were whole
            put = [head + tail] if (head + tail).strip() else []
        places += put != lines[first:last + 1]
        lines[first:last + 1] = put
    return ("\n".join(lines), places, left_out) if places else None
