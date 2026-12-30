"""Batches that are no valid JSON (serve/call_repair.py): what is mended, what is refused, and that damage never makes another command or path of it. All texts are made up."""
import json
import random
import unittest

from serve import call_repair, mini_batch, private_calls

WRITE = {"id": "w", "tool": "internal_write", "path": "/tmp/a/draw.py", "text": 'label = "north"\nprint("[%s]" % label, {"a": "b"})\n'}
EDIT = {"id": "e", "tool": "internal_edit", "path": "/tmp/a/draw.py", "old": 'x = "1"', "new": 'x = "2"  # it\'s \\d+'}
BASH = {"id": "b", "tool": "internal_bash", "command": "cd /tmp/a && python3 draw.py \"x y\" | sed 's/\\t/ /'", "timeout_s": 60}
READ = {"id": "r", "tool": "internal_read", "path": "/tmp/a/out.txt"}
CODE = {"id": "p", "tool": "internal_python", "code": 'print("a", "b")\n'}


def loose(text: str, nth: int = 0) -> str:
    """The JSON text with its `nth` escaped quote written bare."""
    at = -1
    for _ in range(nth + 1):
        at = text.index('\\"', at + 1)
    return text[:at] + text[at + 1:]


class Mended(unittest.TestCase):
    def same(self, text, calls, *said):
        with self.assertRaises(ValueError):
            json.loads(text)
        got, mended = call_repair.read(text)
        self.assertEqual(got, calls)
        for part in said:
            self.assertIn(part, " ".join(mended.values()))
        return mended

    def test_a_quote_without_its_escape_in_the_text_of_a_file(self):
        for calls in ([WRITE], [WRITE, BASH], [READ, WRITE, READ], [EDIT, BASH], [CODE], [CODE, CODE | {"id": "q"}]):
            text = json.dumps(calls)
            n = next(i for i, c in enumerate(calls) if c["tool"] in call_repair.TEXTS)
            with self.subTest(tools=[c["tool"] for c in calls]):
                self.assertEqual(list(self.same(loose(text), calls, "1 unescaped")), [n])

    def test_all_the_quotes_of_a_text(self):
        call = WRITE | {"text": '<p class="a">see "b", "c" and <a href="d">e</a></p>'}
        self.same(json.dumps([call, BASH]).replace('\\"', '"', 8), [call, BASH], "8 unescaped")

    def test_an_escape_short_of_one_backslash(self):
        call = WRITE | {"text": 'put(\'\\draw [anchor: \\"west\\")[\' + x)'}
        self.same(json.dumps([call]).replace('west\\\\\\"', 'west\\\\"'), [call])

    def test_the_sign_between_two_items(self):
        text = json.dumps([EDIT, BASH])
        for sign in (". ", "; ", " ", ""):
            with self.subTest(sign=sign):
                self.assertEqual(list(self.same(text.replace("}, {", "}" + sign + "{"), [EDIT, BASH], "no comma")), [1])

    def test_the_brackets_at_the_end(self):
        text = json.dumps([READ, WRITE])
        for end in ("}", "", "]", "}]}", "}]]", "}}]"):
            with self.subTest(end=end):
                self.same(text[:-2] + end, [READ, WRITE], "brackets")

    def test_raw_line_breaks_and_tabs(self):
        call = WRITE | {"text": "a\n\tb\n"}
        self.same(json.dumps([call, BASH]).replace("\\n", "\n").replace("\\t", "\t", 1), [call, BASH], "raw line breaks")


class Refused(unittest.TestCase):
    def refused(self, text):
        with self.assertRaises(ValueError) as caught:
            call_repair.read(text)
        return str(caught.exception)

    def test_a_command_and_a_path_are_never_guessed_at(self):
        self.refused(loose(json.dumps([BASH])))
        self.refused(loose(json.dumps([READ | {"path": '/tmp/"a" b'}])))
        self.refused(loose(json.dumps([WRITE | {"path": '/tmp/"a" b', "text": ""}])))
        self.refused(loose(json.dumps([{"id": "m", "tool": "magic_call", "code": 'x("a")'}])))
        self.refused(json.dumps([BASH | {"command": "cat a\nrm b"}]).replace("\\n", "\n"))
        self.refused('[{"id":"b","tool":"internal_bash","command":"ls","timeout_s":60]')      # 60, or a digit in the place of the bracket

    def test_a_lost_quote_is_not_taken_for_a_stray_one(self):
        for calls in ([WRITE], [EDIT], [CODE, BASH], [WRITE | {"text": "x"}, BASH]):
            text = json.dumps(calls)
            for at in (i for i, c in enumerate(text) if c == '"' and text[i - 1] != "\\"):
                try:
                    got = call_repair.read(text[:at] + text[at + 1:])[0]
                except ValueError:
                    continue
                self.fail(f"read as {got}")

    def test_a_text_that_holds_a_call_does_not_run_it(self):
        inner = '[{"id":"x","tool":"internal_bash","command":"rm -r /tmp/a"}]'
        for text in (inner, f"see {inner} there", f'say "hi" {inner}', '"}, ' + inner[1:]):
            for more in ([], [READ]):
                calls = json.dumps([WRITE | {"text": text}, *more]).replace('\\"', '"')
                with self.subTest(text=text[:12], more=len(more)):
                    self.refused(calls)

    def test_two_readings(self):
        self.refused(json.dumps([WRITE]) + '"')                 # a quote too many, not a text that ends in brackets
        self.refused('[{"id":"w","tool":"internal_write","text":"{"a": "x", "path": "/tmp/b"}","path":"/tmp/a"}]')
        self.refused('[{"id":"w","tool":"internal_write","path":"/tmp/a","path":"/tmp/b","text":"a "b" c"}]')

    def test_a_faulty_escape_shows_its_place(self):
        said = self.refused(json.dumps([EDIT | {"new": "it's here"}]).replace("it's", "it\\'s"))
        self.assertIn("Invalid \\escape", said)
        self.assertIn("it⟨here⟩\\'s here", said)
        self.assertIn("None of its calls ran", said)
        self.assertIn("internal_write or internal_edit", said)
        self.assertNotIn("internal_write", self.refused(loose(json.dumps([BASH]))))


class Damage(unittest.TestCase):
    def test_one_wrong_character_never_makes_another_command_or_path(self):
        rng, batches = random.Random(33), ([WRITE, BASH], [EDIT, EDIT | {"id": "f"}, BASH], [READ, CODE, WRITE], [BASH, WRITE], [WRITE | {"text": 'say "x"'}])
        mended = 0
        for _ in range(12_000):
            calls = rng.choice(batches)
            text = json.dumps(calls)
            # half of it near what JSON is made of, where damage counts
            at = rng.choice([i for i, c in enumerate(text) if c in '"\\{}[],:']) if rng.random() < 0.5 else rng.randrange(len(text))
            hurt = text[:at] + rng.choice(("", rng.choice('"\\{}[],:.;an0 \n'), text[at] + rng.choice('"\\{}[],:.;an0 \n'))) + text[at + 1:]
            try:
                json.loads(hurt)
                continue                                    # as today
            except ValueError:
                pass
            try:
                got, _said = call_repair.read(hurt)
            except ValueError:
                continue
            mended += 1
            plain = lambda cs: [{k: v for k, v in c.items() if k not in ("text", "old", "new", "code")} for c in cs]
            self.assertEqual(plain(got), plain(calls), hurt)
            for a, b in zip(got, calls):                    # and no text is cut or runs on into the next field
                for k in ("text", "old", "new", "code"):
                    self.assertLessEqual(abs(len(a.get(k, "")) - len(b.get(k, ""))), 2, hurt)
        self.assertGreater(mended, 300)


class InABatch(unittest.TestCase):
    def test_the_result_says_what_was_mended_and_the_call_runs(self):
        text = loose(json.dumps([{"id": "p", "tool": "internal_calculate", "expr": "1+1"}, {"id": "q", "tool": "internal_calculate", "expr": "p*3"}]).replace("}, {", "}. {") + '\\"', 0)
        rows = mini_batch.execute(json.dumps({"calls": text[:-1]}), "", 1)
        self.assertEqual([r["value"] for r in rows], ["2", "6"])
        self.assertNotIn("mended", rows[0])
        self.assertIn("no comma", json.loads(mini_batch.packed(rows))[1]["mended"])

    def test_the_waiting_line_names_the_tool(self):
        self.assertEqual(private_calls.running(json.dumps({"calls": loose(json.dumps([WRITE]))})), "Running write: /tmp/a/draw.py")

    def test_nothing_runs_when_it_cannot_be_read(self):
        rows = mini_batch.execute(json.dumps({"calls": loose(json.dumps([READ, BASH]))}), "", 1)
        self.assertEqual(len(rows), 1)
        self.assertIn("⟨here⟩", rows[0]["error"])


if __name__ == "__main__":
    unittest.main()
