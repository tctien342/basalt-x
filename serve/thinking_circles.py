"""Circles in changing words: a thinking that says the same thing again and again, but never token for token, which the engine's loop guard cannot see.

One word that piles up is the sign. Service.run hands each token of the thinking to `Circles.token`; once it says so, the reply goes back to where the word began to pile up, as from a loop.
The first time a word stands in a line counts nothing: a table or a list has its words once a line, a thinking that goes round says them many times in one.

Measured on 2027-01-02 with the 24 saved thinkings of bench-agnes: the one that goes round has 58 such repeats in 300 words, the others 28 at most; 11 of 1,402 files of code, tables and prose
reach 40, most of them scripts squeezed into one line. There is only one example of such circles, so the limit stands well above the good ones. A decision model that was asked about such places
(190 and 500 tokens of text, performance mode) did not tell them apart by itself."""
from __future__ import annotations

import collections
import re

WINDOW, PILE = 300, 40      # repeats of one word in so many words
APART = 40                  # words between two of a pile at most
WORD = re.compile(r"\d[\d,.]*\d|\w+")
ENDS = re.compile(r"\n|[.!?][\"')*]*\s")


class Circles:
    """One reply's thinking."""

    def __init__(self):
        self.fresh()

    def fresh(self) -> None:
        """Nothing read yet: the thinking begins, or goes on from elsewhere."""
        self.rest, self.k, self.start, self.at, self.found = "", 0, None, 0, False
        self.window, self.count, self.line = collections.deque(), collections.Counter(), set()
        self.piles = {}                         # word -> (the token its pile began behind, its last place)

    def token(self, piece: str, n: int, inside: bool, code: bool) -> bool:
        """One token, the reply's `n`th: True when the thinking goes round, and then `at` of the reply's tokens stand before that. `inside`: of the thinking; `code`: in
        a code block of it, which is not read."""
        if not inside:
            if self.k or self.rest:
                self.fresh()
            return False
        if code:
            return False
        if self.start is None:
            self.start = n - 1
        self.rest += piece
        if (end := next((i for i in range(len(self.rest), 0, -1) if not (self.rest[i - 1].isalnum() or self.rest[i - 1] in "_.,")), 0)):
            chunk, self.rest = self.rest[:end], self.rest[end:]
            last = 0
            for m in WORD.finditer(chunk):
                self._between(chunk[last:m.start()])
                last = m.end()
                self._word(m.group().lower())
            self._between(chunk[last:])
            if ENDS.search(chunk, last):
                self.start = n - 1 if self.rest else n      # a sentence begins
        return self.found

    def _between(self, text: str) -> None:
        if "\n" in text:
            self.line.clear()

    def _word(self, word: str) -> None:
        self.k += 1
        long = len(word) >= (4 if word[0].isdigit() else 6)
        again = long and word in self.line
        self.window.append(word if again else None)
        if len(self.window) > WINDOW and (old := self.window.popleft()) is not None:
            self.count[old] -= 1
        if not long:
            return
        self.line.add(word)
        at, last = self.piles.get(word, (self.start, self.k))
        self.piles[word] = (at if self.k - last <= APART else self.start, self.k)
        if again:
            self.count[word] += 1
            if self.count[word] >= PILE and not self.found:
                self.found, self.at = True, self.piles[word][0]
