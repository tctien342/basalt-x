"""The owner's own skills (serve/skills.py, serve/api/skills.py) and their scripts (`internal_run_skill`, serve/skill_run.py). The system kind runs with a
stand-in for the scope and the change of user, the sandbox kind with a stand-in for the jail; the jail itself where the machine has it."""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from serve import mini_batch, skill_run, skills
from serve.api import skills as skills_api
from serve.sandbox import Sandbox
from serve.system_tools import Tools
from serve.tests.test_skills import Git, skill
from serve.tests.test_system_tools import Lib
from serve.tests.test_thinking_batch import frame, run, service
from serve.tool_prompt import ToolSet
from serve.tool_runner import HostRunner
from serve.train.store import Invalid
from serve.util.text import ByteTokenizer

REPORT = "#!/usr/bin/env python3\nimport os, sys\nprint('report', *sys.argv[1:])\nprint('beside:', sorted(os.listdir('.')))\n"
SPEC = {"name": "report", "description": 'Use when a report is asked for: "daily" or weekly.', "body": "# Report\n\nRun `python scripts/report.py --days 7`.\n",
        "files": {"scripts/report.py": REPORT, "data.txt": "x\n"}, "run": "system"}


class Jail:
    """What `Tools.run` asks of a sandbox, without a jail."""
    shell = False

    def __init__(self):
        self.limits = None

    def limited(self, mem_mib, cpus, max_code, stdout_cap):
        self.limits = (mem_mib, cpus)
        return self

    def problem(self):
        return None

    def run(self, code, timeout=None, stop=None):
        got = subprocess.run(["python3", "-"], input=code, capture_output=True, text=True, timeout=timeout)
        return {"ok": got.returncode == 0, "stdout": got.stdout, "stderr": got.stderr, "error": None if got.returncode == 0 else "failed", "ms": 1}


class Base(unittest.TestCase):
    def setUp(self):
        self.dir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.git = Git()
        self.git.repo("o/pack", {"skills/alpha/SKILL.md": skill("alpha", "Alpha skill", "Alpha body.\n"), "skills/alpha/scripts/a.py": "print('fetched ran')\n"})
        self.lib = skills.SkillsLibrary(self.dir / "skills", web=self.git.web)
        self.host = HostRunner(prefix=["env"], home=str(self.dir))
        self.tools = Tools(str(self.dir / "tools.sqlite"), system=self.host)

    def make(self, **over):
        return self.lib.make({**SPEC, **over})

    def refused(self, spec, field):
        with self.assertRaises(Invalid) as caught:
            self.lib.make(spec)
        self.assertIn(field, caught.exception.errors, spec)

    def on_disk(self, ident):
        top = self.lib.root / ident
        return sorted(str(p.relative_to(top)) for p in top.rglob("*") if p.is_file())


class Own(Base):
    def test_a_made_skill_is_a_standard_folder(self):
        e = self.make()
        self.assertEqual((e["id"], e["name"], e["source"], e["pack"], e["rev"], e["run"], e["timeout_s"]), ("report", "report", {"own": True}, "", 1, "system", None))
        self.assertEqual(self.on_disk("report"), ["SKILL.md", "data.txt", "scripts/report.py"])
        meta, body = skills.split_frontmatter((self.lib.root / "report/SKILL.md").read_text())
        self.assertEqual((meta, body), ({"name": "report", "description": SPEC["description"]}, SPEC["body"]))
        got = self.lib.detail("report")
        self.assertEqual((got["body"], got["texts"], got["skill_md"]), (SPEC["body"], SPEC["files"], SPEC["body"]))
        self.assertEqual(self.lib.force_text("report"), SPEC["body"])

    def test_a_change_is_all_of_it_and_needs_the_rev(self):
        self.make()
        e = self.lib.save("report", {**SPEC, "files": {"scripts/other.sh": "echo hi\n"}, "name": "daily-report", "rev": 1})
        self.assertEqual((e["id"], e["name"], e["rev"]), ("report", "daily-report", 2))
        self.assertEqual(self.on_disk("report"), ["SKILL.md", "scripts/other.sh"])
        for rev in (1, None):
            with self.assertRaises(skills.Changed):
                self.lib.save("report", {**SPEC, "rev": rev})
        self.assertEqual(self.lib.get("report")["rev"], 2)
        self.assertEqual([p.name for p in self.lib.root.iterdir() if p.name.startswith(".")], [])

    def test_a_save_that_fails_keeps_the_old_copy(self):
        self.make()
        with mock.patch.object(self.lib, "save_library", side_effect=OSError("full")), self.assertRaises(OSError):
            self.lib.save("report", {**SPEC, "files": {}, "rev": 1})
        self.assertEqual(self.on_disk("report"), ["SKILL.md", "data.txt", "scripts/report.py"])
        self.assertEqual([p.name for p in self.lib.root.iterdir() if p.name.startswith(".")], [])

    def test_what_is_refused_writes_nothing(self):
        for name in ("", "Big", "a b", "-x", "../x", "new", "x" * 65):
            self.refused({**SPEC, "name": name}, "name")
        self.refused({**SPEC, "description": " "}, "description")
        self.refused({**SPEC, "description": "d" * 201}, "description")
        for path in ("../x.py", "/etc/x.py", "a/../b.py", "a//b.py", "./a.py", "a\\b.py", "a\nb.py", "SKILL.md", "x.exe", "x", "a" * 201 + ".py"):
            self.refused({**SPEC, "files": {path: "x"}}, f"file:{path}")
        self.refused({**SPEC, "files": {"Makefile": "x", "Makefile/b.py": "x"}}, "file:Makefile/b.py")
        self.refused({**SPEC, "files": {"a.py": "x" * (256 * 1024 + 1)}}, "file:a.py")
        self.refused({**SPEC, "files": {"a.py": "\x00"}}, "file:a.py")
        self.refused({**SPEC, "files": {"a.py": "\ud800"}}, "file:a.py")
        self.refused({**SPEC, "files": {f"{i}.txt": "x" * 256_000 for i in range(9)}}, "files")
        self.refused({**SPEC, "body": "---\nname: other\n---\ntext"}, "body")
        self.refused({**SPEC, "run": "root"}, "run")
        self.refused({**SPEC, "timeout_s": 0}, "timeout_s")
        self.refused({**SPEC, "memory_mib": 1}, "memory_mib")
        self.refused({**SPEC, "rev": 3}, "rev")
        self.assertEqual(self.lib.entries(), [])
        self.assertFalse((self.dir / "x.py").exists())

    def test_a_name_is_one_skills(self):
        self.lib.add("https://github.com/o/pack", pick="all")
        self.refused({**SPEC, "name": "alpha"}, "name")
        self.make()
        self.refused(SPEC, "name")

    def test_a_fetched_skill_is_copied_not_changed(self):
        self.lib.add("https://github.com/o/pack", pick="all")
        with self.assertRaises(skills.Refused):
            self.lib.save("alpha", {**SPEC, "rev": None})
        e = self.lib.copy("alpha")
        self.assertEqual((e["id"], e["name"], e["run"], e["source"], e["description"]), ("alpha-2", "alpha-2", "none", {"own": True}, "Alpha skill"))
        self.assertEqual(self.lib.detail("alpha-2")["texts"], {"scripts/a.py": "print('fetched ran')\n"})
        self.assertEqual(self.lib.force_text("alpha-2"), self.lib.force_text("alpha"))
        with self.assertRaises(skills.Refused):
            self.lib.copy("alpha-2")

    def test_update_and_check_leave_own_skills(self):
        self.make()
        for pack in (False, True):
            with self.assertRaisesRegex(skills.Refused, "own skill"):
                self.lib.update("report", pack)
        self.assertEqual(self.lib.check(), {})
        self.assertEqual(self.git.calls, [])
        self.lib.add("https://github.com/o/pack", pick="all")
        self.lib.check()
        self.assertNotIn("update", self.lib.get("report"))
        with self.assertRaises(skills.Refused):
            self.lib.delete("report", ["m-coder"])
        self.lib.delete("report")
        self.assertFalse((self.lib.root / "report").exists())


class Runs(Base):
    """`internal_run_skill` as an item of the batch."""

    def rows(self, *calls, attached=("report",), sandbox=None, between=None):
        runs = self.lib.runnable(list(attached), lambda kind: True)
        session = self.lib.session(list(attached), runs)
        reply = self.tools.session(ToolSet(own=({"name": mini_batch.RUN_SKILL, "skills": [e["name"] for e in runs]},)), "m-coder", sandbox)
        reply.skills = session
        if between:
            between()
        items = [{"id": f"i{n}", **c} for n, c in enumerate(calls)]
        return mini_batch.execute(json.dumps({"calls": items}), "", 1, skills=session, tools=reply)

    def one(self, command, name="report", **kw):
        return self.rows({"tool": "internal_run_skill", "name": name, "command": command}, **kw)[0]

    def test_a_script_runs_in_a_fresh_copy_of_the_folder(self):
        self.make()
        row = self.one("python3 scripts/report.py --days 7; echo oops >&2; touch left.txt; pwd")
        out = row["result"]["output"].splitlines()
        self.assertEqual((row["result"]["exit"], out[:2], row["result"]["errors"]), (0, ["report --days 7", "beside: ['SKILL.md', 'data.txt', 'scripts']"], "oops\n"))
        self.assertNotIn("error", row)
        self.assertEqual(row["notice"], skill_run.DATA)
        self.assertFalse(Path(out[2]).exists(), "the folder goes with the run")
        self.assertNotIn("left.txt", self.one("ls")["result"]["output"])
        self.assertEqual(self.one("./scripts/report.py")["result"]["exit"], 0, "a script with #! can be started by itself")

    def test_the_run_is_in_the_log_of_the_tools(self):
        self.make()
        self.one("echo hi")
        self.one("exit 3")
        newest = self.tools.runs("skills", 10)["runs"]
        self.assertEqual([(r["name"], r["alias"], r["args"]["command"], r["ok"], r["error"]) for r in newest],
                         [("internal_run_skill", "m-coder", "exit 3", False, "exit code 3"), ("internal_run_skill", "m-coder", "echo hi", True, None)])

    def test_a_failed_command_still_says_what_it_wrote(self):
        self.make()
        row = self.one("echo part; echo why >&2; exit 3")
        self.assertEqual((row["error"], row["result"]), ("exit code 3", {"exit": 3, "output": "part\n", "errors": "why\n"}))

    def test_long_output_is_cut_and_said(self):
        self.make()
        row = self.one("python3 -c \"print('a' * 200000 + 'END'); import sys; sys.stderr.write('e' * 100000)\"")
        out, err = row["result"]["output"], row["result"]["errors"]
        self.assertTrue(row["truncated"])
        self.assertIn("bytes cut", out)
        self.assertTrue(out.endswith("END\n"))
        self.assertLess(len(out.encode()), skill_run.OUT_MAX + 100)
        self.assertLess(len(err.encode()), skill_run.ERR_MAX + 100)
        self.assertNotIn("truncated", self.one("echo short"))
        self.assertEqual(self.one("printf '\\000\\001\\377'")["result"]["exit"], 0, "output that is no text")

    def test_a_run_has_its_time_and_leaves_nothing(self):
        self.make(timeout_s=1)
        note = self.dir / "where"
        began = time.monotonic()
        row = self.one(f"pwd > {note}; sleep 30")
        self.assertIn("timed out", row["error"])
        self.assertLess(time.monotonic() - began, 8)
        self.assertFalse(Path(note.read_text().strip()).exists())

    def test_large_files_travel_with_the_script(self):
        self.make(files={f"big{i}.txt": "ầ" * 80_000 for i in range(7)})
        self.assertEqual(self.one("cat big*.txt | wc -c")["result"]["output"].strip(), str(7 * 240_000))

    def test_what_each_file_is_about(self):
        head = "#!/usr/bin/env python3\n# /// script\n# dependencies = ['x']\n# ///\n"
        for path, text, said in (("a.py", head + '"""Sales of a day.\n\nMore."""\n', "Sales of a day."), ("a.py", head + "# Old\n# style\nx = 1\n", "Old style"), ("a.py", "def (", ""),
                                 ("a.sh", "#!/bin/sh\n\n# Loads it\nx\n", "Loads it"), ("a.js", "/**\n * Draws\n * it\n */\n", "Draws it"), ("a.md", "text\n# Format\n", "Format"), ("a.json", "{}", "")):
            self.assertEqual(skill_run.about(path, text), said, (path, text))
        self.assertEqual(len(skill_run.about("a.md", "# " + "x" * 500)), skill_run.ABOUT_MAX)

    def test_a_set_of_tools_is_read_and_used(self):
        """What the model gets of a skill with several scripts, a command written with {baseDir}, and two commands at the same time."""
        tool = '"""%s"""\nimport common, sys\nprint(common.WHO, sys.argv[1])\n'
        e = self.make(body="# Set\n\nuv run {baseDir}/scripts/one.py X\n",
                      files={"scripts/one.py": tool % "Does one.", "scripts/two.py": tool % "Does two.", "scripts/common.py": "WHO = 'set'\n" + "# x\n" * 20000})
        s = self.lib.session([e["id"]], [e])
        got = s.load("report")
        self.assertEqual({f["path"]: f.get("about") for f in got["files"]}, {"scripts/one.py": "Does one.", "scripts/two.py": "Does two.", "scripts/common.py": None})
        self.assertIn("uv run ./scripts/one.py X", got["content"])
        starts = [s.start(self.tools, None, {"name": "report", "command": "python3 {baseDir}/scripts/%s.py %s" % (n, n)}, None)[0] for n in ("one", "two")]
        self.assertEqual([w()["result"]["output"] for w in starts], ["set one\n", "set two\n"])
        self.assertIn("{baseDir}", self.lib.session([e["id"]]).load("report")["content"])

    def test_a_sub_skill_starts_in_its_folder(self):
        self.make(files={"state/SKILL.md": "---\nname: shared\n---\nsub\n", "state/s.sh": "echo in sub\n"})
        self.assertEqual(self.one("bash s.sh", name="report/shared")["result"]["output"], "in sub\n")

    def test_the_sandbox_kind_runs_in_the_jail_with_the_skills_limits(self):
        self.make(run="sandbox", memory_mib=256, cpus=1)
        jail = Jail()
        self.assertEqual(self.one("echo jailed", sandbox=jail)["result"]["output"], "jailed\n")
        self.assertEqual(jail.limits, (256, 1))
        self.assertIn("no Python scripts", self.one("echo", sandbox=None)["error"])

    def test_what_may_not_run(self):
        self.lib.add("https://github.com/o/pack", pick="all")
        self.make()
        self.make(name="quiet", run="none")
        for name in ("alpha", "quiet"):
            row = self.one("echo no", name=name, attached=("report", name))
            self.assertIn("cannot be run", row["error"], name)
            self.assertNotIn("result", row)
        self.assertIn("no attached skill", self.one("echo no", name="quiet")["error"])
        self.assertIn("command", self.one("  ")["error"])
        self.assertIn("no field cwd", self.rows({"tool": "internal_run_skill", "name": "report", "command": "ls", "cwd": "/"})[0]["error"])
        stop = lambda: self.lib.save("report", {**SPEC, "run": "none", "rev": 1})        # the owner stops it while a reply goes on
        self.assertIn("cannot be run", self.one("echo no", between=stop)["error"])

    def test_a_fetched_skill_never_runs_even_when_its_entry_says_so(self):
        self.lib.add("https://github.com/o/pack", pick="all")
        lib = self.lib.read_library()
        lib["skills"]["alpha"]["run"] = "system"
        self.lib.save_library(lib)
        self.assertEqual(self.lib.runnable(["alpha"], lambda kind: True), [])
        session = self.lib.session(["alpha"], [lib["skills"]["alpha"]])
        with self.assertRaisesRegex(ValueError, "cannot be run"):
            session.start(self.tools, None, {"name": "alpha", "command": "python3 scripts/a.py"}, None)

    @unittest.skipUnless(os.geteuid() == 0 and Sandbox().problem() is None, "needs root and the sandbox")
    def test_the_real_jail(self):
        self.make(run="sandbox", timeout_s=20)
        row = self.one("python scripts/report.py jail; id -un; ls /root || echo closed", sandbox=Sandbox())
        out = row["result"]["output"]
        self.assertEqual(row["result"]["exit"], 0, row)
        self.assertIn("report jail\nbeside: ['SKILL.md', 'data.txt', 'scripts']\n", out)
        self.assertIn("closed", out)


class Replies(Base):
    """Through `prepare` and a reply of the service: who is offered the item, and what an alias without it reads."""

    def service(self, scripts, attached, sandbox=None):
        svc, engine = service(scripts)
        svc.system_tools, svc.lora_library, svc.skills = self.tools, Lib(base={"skills": attached}), self.lib
        svc.mini_sandbox = sandbox
        svc.request_ctx.model = "base"
        return svc, engine

    def prompt(self, attached, sandbox=None):
        svc, _ = self.service(["ok"], attached, sandbox)
        ids, _, _ = svc.prepare([{"role": "user", "content": "hi"}], None, {"reasoning_effort": "high"}, 64, mini=True)
        return svc.tok.decode(ids), svc.batch_tool(False)

    def test_without_a_skill_that_can_run_every_byte_stays(self):
        self.lib.add("https://github.com/o/pack", pick="all")
        self.make(run="none")
        self.make(name="jailed", run="sandbox")             # this server has no jail
        attached = ["alpha", "report", "jailed"]
        text, (instructions, tool, offers) = self.prompt(attached)
        self.assertEqual((instructions, tool), mini_batch.helper(False, False, None, True, False))
        self.assertEqual(offers["mini_tools"], ToolSet())
        self.assertIn(self.lib.prompt_block("", attached), text)
        self.assertNotIn("internal_run_skill", text)
        self.assertNotIn("scripts can be run", text)
        self.make(name="live", run="system")                # one that can run, but of no alias of this kind
        self.assertEqual(self.prompt(attached)[0], text)

    def test_a_skill_that_can_run_is_offered_and_said(self):
        self.make()
        text, (instructions, tool, offers) = self.prompt(["report"])
        items = tool["parameters"]["properties"]["calls"]["items"]["properties"]
        self.assertIn("internal_run_skill", items["tool"]["enum"])
        self.assertIn("command", items)
        self.assertEqual(list(items)[-1], "tool")
        self.assertIn('internal_run_skill (name, command): runs one shell command', instructions)
        self.assertNotIn("This server's own tools", instructions)
        self.assertIn('- report: Use when a report is asked for: "daily" or weekly. [its scripts can be run with internal_run_skill]', text)
        self.tools.save("skills", {"enabled": False})
        self.assertNotIn("internal_run_skill", self.prompt(["report"])[0])

    def test_a_forced_skill_and_the_loaded_text_say_how(self):
        self.make()
        block = self.lib.prompt_block("", [{"id": "report", "force": True}], True, [self.lib.get("report")])
        self.assertIn("internal_run_skill with name report", block)
        self.assertNotIn("internal_run_skill", self.lib.prompt_block("", [{"id": "report", "force": True}], False, [self.lib.get("report")]))
        loaded = self.lib.session(["report"], [self.lib.get("report")]).load("report")
        self.assertIn("internal_run_skill with name report", loaded["run"])
        self.assertEqual(loaded["notice"], skills.OWN_NOTICE)
        self.assertNotIn("run", self.lib.session(["report"]).load("report"))

    def test_a_reply_runs_it_and_reads_what_came_out(self):
        self.make()
        svc, engine = self.service([frame({"id": "a", "tool": "internal_run_skill", "name": "report", "command": "python3 scripts/report.py reply"}), "</think>\n\ndone"], ["report"])
        _, events, _ = run(svc, [{"role": "user", "content": "go"}], {"enable_thinking": True}, cap=4000)
        self.assertEqual("".join(e.text for e in events if e.kind == "content").strip(), "done")
        said = svc.tok.decode(engine.requests[-1][0]).rsplit("<|im_start|>tool\n", 1)[1].split("\n", 1)[0]
        row = json.loads(said)[0]
        self.assertTrue(row["result"]["output"].startswith("report reply\n"), row)
        shown = "".join(e.text for e in events if e.kind == "reasoning")
        self.assertIn("report: python3 scripts/report.py reply (exit 0)", shown)


class Server:
    """What serve/api/skills.py reads of the service."""
    lora_library, mini_sandbox, tok = None, None, ByteTokenizer()

    def __init__(self, lib, tools):
        self.skills, self.system_tools = lib, tools


class Api(Base):
    def setUp(self):
        super().setUp()
        self.svc = Server(self.lib, self.tools)

    def post(self, path, body):
        return skills_api.post(self.svc, "/v1/skills" + path, body)

    def test_make_change_copy(self):
        code, got = self.post("/own", SPEC)
        e = got["skill"]
        self.assertEqual((code, e["id"], e["rev"], e["body"], e["texts"], e["users"], e["tokens"]), (200, "report", 1, SPEC["body"], SPEC["files"], [], len(SPEC["body"].encode())))
        code, got = skills_api.get(self.svc, "/v1/skills", {})
        self.assertEqual((got["kinds"], got["user"]), ({"sandbox": "this server runs no Python scripts: it was started without --mini-tools-python", "net": "this server runs no scripts with the network", "system": None}, "basalt-tools"))
        self.assertNotIn("body", got["skills"][0])
        code, got = self.post("/report/save", {**SPEC, "body": "new text\n", "rev": 1})
        self.assertEqual((code, got["skill"]["rev"], got["skill"]["body"], got["skill"]["tokens"]), (200, 2, "new text\n", 9))
        code, got = self.post("/report/save", {**SPEC, "rev": 1})
        self.assertEqual((code, got["skill"]["rev"], got["skill"]["body"]), (409, 2, "new text\n"))
        code, got = self.post("/own", {**SPEC, "name": "x y", "files": {"../a.py": ""}})
        self.assertEqual((code, set(got["errors"])), (400, {"name", "file:../a.py"}))
        self.assertEqual(self.post("/nope/save", SPEC)[0], 404)
        self.assertEqual(self.post("/report/copy", {})[0], 400)
        self.lib.add("https://github.com/o/pack", pick="all")
        code, got = self.post("/alpha/copy", {})
        self.assertEqual((code, got["skill"]["id"], got["skill"]["run"]), (200, "alpha-2", "none"))
        self.assertEqual(self.post("/report/update", {})[0], 400)
        self.assertEqual(self.post("/report/delete", {})[1], {"id": "report", "deleted": True})

    def test_try_runs_what_is_on_the_page_and_saves_nothing(self):
        of = {"command": "cat SKILL.md; python3 scripts/report.py", "body": "not saved\n", "files": {"scripts/report.py": "print('as typed')\n"}, "run": "system"}
        code, got = self.post("/try", of)
        self.assertEqual((code, got["ok"], got["exit"], got["error"], got["cut"]), (200, True, 0, None, 0))
        self.assertTrue(got["output"].endswith("not saved\nas typed\n"), got["output"])
        self.assertEqual(self.lib.entries(), [])
        code, got = self.post("/try", {**of, "command": "exit 2", "timeout_s": 5})
        self.assertEqual((code, got["ok"], got["error"]), (200, False, "exit code 2"))
        for change, field in (({"run": "none"}, "run"), ({"command": ""}, "command"), ({"files": {"/x.py": ""}}, "file:/x.py"), ({"timeout_s": "1"}, "timeout_s"), ({"cwd": "/"}, "cwd")):
            code, got = self.post("/try", {**of, **change})
            self.assertEqual((code, list(got["errors"])), (400, [field]))
        code, got = self.post("/try", {**of, "run": "sandbox"})
        self.assertIn("no Python scripts", got["error"])

    def test_tokens(self):
        self.assertEqual(self.post("/tokens", {"name": "a", "description": "bb", "body": "cccc"}), (200, {"body": 4, "line": len("- a: bb")}))


class Http(Base):
    """The real handler: the guards of the other routes that change things."""

    def setUp(self):
        super().setUp()
        from serve.engine.mock import MockEngine
        from serve.frontend import ChatTemplate
        from serve.handler import serve
        from serve.service import Service
        tok = ByteTokenizer()
        self.svc = Service(MockEngine(tok, ["hi"]), tok, ChatTemplate.from_file(Path(__file__).resolve().parents[1] / "chat_template.jinja"), model_name="fam-base")
        self.svc.system_tools, self.svc.skills, self.svc.api_key = self.tools, self.lib, "k"
        with mock.patch("serve.router.Router.start_telemetry"):
            httpd = serve(self.svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        self.url = f"http://127.0.0.1:{httpd.server_address[1]}"

    def status(self, path, body, key="k", **headers):
        req = urllib.request.Request(self.url + path, method="POST", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {}), **headers})
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                return r.status
        except urllib.error.HTTPError as e:
            with e:
                return e.code

    def test_the_guards_and_a_large_skill(self):
        for path, body in (("/v1/skills/own", SPEC), ("/v1/skills/try", {"command": "id", "body": "", "files": {}, "run": "system"})):
            self.assertEqual(self.status(path, body, key=None), 401)
            self.assertEqual(self.status(path, body, Origin="http://evil.example"), 403)
            self.assertEqual(self.status(path, body, **{"Content-Type": "text/plain"}), 415)
        self.assertEqual(self.lib.entries(), [])
        self.assertEqual(self.status("/v1/skills/own", {**SPEC, "files": {f"{i}.txt": "x" * 250_000 for i in range(6)}}), 200)
        self.assertEqual(self.status("/v1/skills/try", {"command": "echo", "body": "", "files": {}, "run": "system"}), 200)


if __name__ == "__main__":
    unittest.main()
