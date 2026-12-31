"""Changes put into a file (serve/compare/patch.py)."""
import time
import unittest

from serve.compare.check import fenced, file_of, is_whole
from serve.compare.patch import blocks, patched


def change(old, new):
    return f"<<<<<<< SEARCH\n{old}\n=======\n{new}\n>>>>>>> REPLACE\n"


class Patch(unittest.TestCase):
    FILE = "a\n  b;\n  c\nd = 1; e = 2;\n<pre>\n=======\n</pre>"

    def put(self, old, new):
        """`FILE` with one text in the place of another."""
        self.assertEqual(self.FILE.count(old), 1)
        return self.FILE.replace(old, new)

    def test_one_and_several(self):
        self.assertEqual(patched(self.FILE, "So:\n```\n" + change("e = 2", "e = 3") + "```"), (self.put("e = 2", "e = 3"), 1, 0))
        self.assertEqual(patched(self.FILE, change("  b;", "  b;\n  bb;") + "and\n" + change("bb;\n  c", "C")), (self.put("  b;\n  c", "  b;\n  C"), 2, 0))
        self.assertEqual(patched(self.FILE, "<<<<<<< SEARCH\n  c\n=======\n>>>>>>> REPLACE"), (self.put("  c\n", ""), 1, 0))

    def test_what_cannot_be_used(self):
        for wrote in (change("nope", "x"), change("=", "x"), change("b", "b"), change("", "x"), change(" ", "x"), "no", "", change("a\nb;", "x"), change("nope", "x") + change("=", "x") + change("a", "a"),
                      "<<<<<<< SEARCH\na\n=======\nb\n", change("a", "b") + "<<<<<<< SEARCH\nd", "<<<<<<< SEARCH\na\n>>>>>>> REPLACE\n", change("  C", "x"), change("e  = 2", "x")):
            self.assertIsNone(patched(self.FILE, wrote), wrote)

    def test_what_does_not_fit_is_left_out(self):
        good = self.put("e = 2", "e = 3")
        for more, left in ((change("nope", "x"), 1), (change("=", "x"), 1), (change("e = 2", "e = 4"), 1), (change("nope", "x") + change("", "y"), 2), (change("a", "a"), 0)):
            self.assertEqual(patched(self.FILE, change("e = 2", "e = 3") + more), (good, 1, left), more)
        self.assertEqual(patched(self.FILE, change("nope", "x") + change("e = 2", "e = 3")), (good, 1, 1))

    def test_what_is_forgiven(self):
        self.assertEqual(patched(self.FILE, change("b;\nc", "B;\n\n  C")), (self.put("  b;\n  c", "  B;\n\n    C"), 1, 0))
        self.assertEqual(patched(self.FILE, change("    b;\n    c  ", "    B;")), (self.put("  b;\n  c", "  B;"), 1, 0))
        self.assertEqual(patched("a  \n\tb\nc", change("a\n\tb", "x")), ("x\nc", 1, 0))
        moved = "\n".join("  " + x for x in change("d = 1; e = 2;", "d = 3;").split("\n"))            # the marks too
        self.assertEqual(patched(self.FILE, moved), (self.put("d = 1; e = 2;", "d = 3;"), 1, 0))

    def test_lines_that_look_like_the_divider(self):
        self.assertEqual(patched(self.FILE, change("<pre>\n=======\n</pre>", "<i>")), (self.put("<pre>\n=======\n</pre>", "<i>"), 1, 0))
        self.assertEqual(patched(self.FILE, change("</pre>", "=======\n</pre>")), (self.put("</pre>", "=======\n</pre>"), 1, 0))
        self.assertEqual(patched(self.FILE, change("<pre>\n=======", "<pre>\n=======\n=======")), (self.put("<pre>\n=======", "<pre>\n=======\n======="), 1, 0))

    def test_other_line_ends(self):
        self.assertEqual(patched("a\r\nb  \r\nc\r\n", change("b", "x\ny")), ("a\r\nx\r\ny  \r\nc\r\n", 1, 0))
        self.assertEqual(patched("a\r\nb\r\nc", change("a\nb", "x\ny").replace("\n", "\r\n")), ("x\r\ny\r\nc", 1, 0))

    def test_a_long_file(self):
        file, began = "\n".join(f"  line {i};" for i in range(40_000)), time.monotonic()
        self.assertIsNone(patched(file, change("\n=======\n".join("ab"), "x\n" + "=======\n" * 1000)))
        self.assertEqual(patched(file, "".join(change(f"line {i};\nline {i + 1};", "x") for i in range(0, 60, 2)))[1], 30)
        self.assertLess(time.monotonic() - began, 10)

    def test_a_whole_file_in_its_place(self):
        for text, kind, whole in (("```html\n<!-- a --><!DOCTYPE html><p>a</p>\n```", "html", True), ("Sure\n<html><p>a</p></html>", "html", True), ("```html\n<p>only this line</p>\n```", "html", False),
                                  ("```svg\n<?xml version='1.0'?><svg viewBox='0 0 1 1'/>\n```", "svg", True), ("<svg viewBox='0 0 1 1'></svg>", "html", False), ("no", "html", False)):
            self.assertEqual(is_whole(text, kind), whole, text)
        self.assertEqual(blocks("no"), [])

    def test_a_file_stays_whole_in_its_block(self):
        for text in ("<p>\n```\nx\n```\n</p>", "<p>a</p>\n", "<p>a"):
            self.assertEqual(file_of(fenced(text, "html"), "html"), (text, True))


if __name__ == "__main__":
    unittest.main()
