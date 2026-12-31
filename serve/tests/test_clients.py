"""Which client asks: what each one sends, as its source has it."""
import json
import unittest

from serve import clients


def who(headers=None, **req):
    return clients.of(headers or {}, req)


SENT = [
    ("claude-code", "2.1.358", {"User-Agent": "claude-cli/2.1.358 (external, cli)", "x-app": "cli", "X-Claude-Code-Session-Id": "s"}),
    ("claude-agent-sdk", "0.4.2", {"User-Agent": "claude-cli/2.1.358 (external, sdk-ts, agent-sdk/0.4.2)", "X-Claude-Code-Session-Id": "s"}),
    ("omp", "19.9.1", {"User-Agent": "omp/19.9.1", "x-app": "cli", "X-Claude-Code-Session-Id": "s"}),
    ("qwen", "0.35.1", {"User-Agent": "claude-cli/0.35.1 (external, cli)", "x-app": "cli"}),
    ("qwen", "0.35.1", {"User-Agent": "QwenCode/0.35.1 (linux; x64)"}),
    ("codex", "0.99.0", {"originator": "codex_exec", "User-Agent": "codex_exec/0.99.0 (Ubuntu 24.4.0; x86_64) xterm"}),
    ("codex", "1.2.3", {"originator": "Codex Desktop", "User-Agent": "Codex Desktop/1.2.3 (Mac OS 26.0.0; arm64)"}),
    ("codex", None, {"User-Agent": "mine/1.0", "x-codex-window-id": "w"}),
    ("opencode", "1.19.6", {"User-Agent": "opencode/1.19.6 ai-sdk/provider-utils/4.0.1 runtime/bun/1.3"}),
    ("opencode", "2.7.0", {"User-Agent": "opencode/stable/2.7.0/cli", "x-opencode-session-id": "s"}),
    ("kilo", "7.11.3", {"User-Agent": "Kilo-Code/7.11.3 ai-sdk/provider-utils/4.0.1", "X-Title": "Kilo Code"}),
    ("kilo", "7.11.3", {"User-Agent": "kilo/stable/7.11.3/cli"}),
    ("roo", "3.53.0", {"User-Agent": "RooCode/3.53.0", "X-Title": "Roo Code"}),
    ("pi", "1.12.0", {"User-Agent": "pi/1.12.0 (linux; node/24.1.0; x64)"}),
    ("crush", "1.2.1", {"User-Agent": "Charm-Crush/1.2.1 (https://charm.land/crush)"}),
    ("goose", "1.65.0", {"User-Agent": "goose/1.65.0"}),
    ("copilot", "0.80.0", {"User-Agent": "GitHubCopilotChat/0.80.0"}),
    ("kimi", "2.12.0", {"User-Agent": "kimi-code-cli/2.12.0"}),
    ("grok", "1.0.122", {"User-Agent": "grok-pager/1.0.122 grok-shell/1.0.122 (linux; x86_64)"}),
    ("open-webui", None, {"User-Agent": "Python/3.12 aiohttp/3.12.1", "X-OpenWebUI-Chat-Id": "c"}),
    ("anythingllm", "1.21.0", {"User-Agent": "AnythingLLM/1.21.0"}),
    ("sillytavern", None, {"User-Agent": "SillyTavern", "X-Title": "SillyTavern"}),
    ("lobechat", "2.3.12", {"User-Agent": "lobehub/2.3.12"}),
    ("openai", "3.77.0", {"User-Agent": "AsyncOpenAI/Python 3.77.0"}),
    ("anthropic", "1.25.0", {"User-Agent": "Anthropic/JS 1.25.0"}),
    ("vercel", "4.0.1", {"User-Agent": "ai-sdk-openai/4.0.1 ai-sdk-provider-utils/5.0.0 runtime/node.js/24"}),
    ("curl", "8.14.1", {"User-Agent": "curl/8.14.1"}),
    ("python", "3.12", {"User-Agent": "Python/3.12 aiohttp/3.12.1"}),
    ("web", None, {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64)", "Origin": "https://chat.example"}),
    ("console", None, {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64)", "Sec-Fetch-Site": "same-origin"}),
    ("unknown", None, {"User-Agent": "something-else/1.0"}),
]


class Clients(unittest.TestCase):
    def test_by_headers(self):
        for ident, version, headers in SENT:
            with self.subTest(ident, headers=headers):
                got = who(headers)
                self.assertEqual((got["id"], got.get("version")), (ident, version))
                self.assertTrue(got["name"] and got["kind"])

    def test_the_prompt_tells_when_the_headers_name_only_a_library(self):
        sdk = {"User-Agent": "OpenAI/JS 7.83.0"}
        self.assertEqual(who(sdk, messages=[{"role": "system", "content": "You are Cline, an AI coding agent."}])["id"], "cline")
        self.assertEqual(who(sdk, instructions="You are Codex, an agent based on GPT-6. More.")["id"], "codex")
        self.assertEqual(who({}, system=[{"type": "text", "text": "x-anthropic-billing-header: cc_version=2.1.358"}, {"type": "text", "text": "Be short."}])["id"], "claude-code")
        self.assertEqual(who(sdk, input=[{"role": "developer", "content": [{"type": "input_text", "text": "You are Kilo, the best coding agent on the planet."}]}])["id"], "kilo")
        self.assertEqual(who(sdk, tools=[{"type": "function", "function": {"name": n}} for n in ("replace_in_file", "plan_mode_respond", "read_file")])["id"], "cline")

    def test_two_pose_as_claude_code_but_not_in_their_prompt(self):
        posing = {"User-Agent": "claude-cli/2.1.358 (external, cli)", "X-Claude-Code-Session-Id": "s"}
        system = [{"type": "text", "text": "You are Claude Code, Anthropic's official CLI for Claude."}, {"type": "text", "text": "You are omp's trusted coding assistant."}]
        self.assertEqual((who(posing, system=system)["id"], who(posing, system=system[:1])["id"]), ("omp", "claude-code"))

    def test_pi_bolt_is_pi(self):
        words = "You are a coding assistant running inside Pi-Bolt, a build of pi (a coding agent harness) compiled ahead of time."
        self.assertEqual(clients.of({}, {"messages": [{"role": "system", "content": words}]})["id"], "pi")           # as kept rows are told, without headers
        self.assertEqual(clients.of({"User-Agent": "pi/1.11.0 (linux; bun/1.5.1; x64)"}, {}).get("version"), "1.11.0")

    def test_a_user_who_speaks_of_a_client_is_not_that_client(self):
        talk = [{"role": "user", "content": "What does “You are Cline, an AI coding agent.” mean?"}]
        self.assertEqual(who({"User-Agent": "OpenAI/Python 3.77.0"}, messages=talk)["id"], "openai")
        self.assertEqual(who({}, system="Be short. " * 700 + "You are Cline, an AI coding agent.")["id"], "unknown")

    def test_nothing_of_a_header_is_kept_but_a_plain_version(self):
        got = who({"User-Agent": "claude-cli/2.1.358 (external, cli, client-app/private-name)", "X-Claude-Code-Session-Id": "secret"})
        self.assertEqual(got, {"id": "claude-code", "name": "Claude Code", "kind": "harness", "version": "2.1.358"})

    def test_a_strange_request_has_no_client(self):
        for req in ({}, {"messages": "no list"}, {"messages": [1, None, {"role": "system", "content": 3}]}, {"tools": [None, {"function": 4}], "system": {"a": 1}}, {"input": [[]]}):
            self.assertEqual(clients.of({}, req)["id"], "unknown")

    def test_rows_that_were_kept_without_a_client(self):
        self.assertEqual(clients.by_text({"input": json.dumps({"console": True, "messages": []})}), "console")
        self.assertEqual(clients.by_text({"input": json.dumps({"system": "You are Claude Code, Anthropic's official CLI for Claude."})}), "claude-code")
        self.assertEqual(clients.by_text({"input": '{"messages": [{"role": "us', "tools": [{"name": n} for n in ("exec_command", "write_stdin", "update_plan")]}), "codex")
        self.assertEqual((clients.by_text({"input": "[1]"}), clients.by_text(None)), ("unknown", "unknown"))

    def test_what_only_one_client_asks_for(self):
        aio, js, title = {"User-Agent": "Python/3.11 aiohttp/3.12.15"}, {"User-Agent": "langchainjs-openai/1.0.0 (node/v24.0.0)"}, "### Task:\nGenerate a concise, 3-5 word title with an emoji summarizing the chat history.\n### Guidelines:\n- Made up"
        user = lambda text: {"messages": [{"role": "user", "content": text}]}
        for text in (title, "### Task:\nGenerate a concise title summarizing the chat history.\n", "### Task:\nPredict 3-5 useful messages this user might naturally send next to advance their current objective.\n",
                     "### Task:\nSuggest 3-5 relevant follow-up questions or prompts in the chat's primary language that", "### Task:\nGenerate 1-3 broad tags categorizing the main themes of the chat history, along with",
                     "### Task:\nAnalyze the chat history to determine the necessity of generating search queries, in the given language."):
            self.assertEqual(clients.proof(aio, user(text)), "open-webui", text)
        self.assertEqual(clients.proof(js, user("Provide a concise, 5-word-or-less title for the conversation, using title case conventions. Only return the title itself.\n\nConversation:\nUser: a")), "librechat")
        self.assertEqual(clients.proof(js, user("Analyze this conversation and provide:\n1. The detected language of the conversation\n2. A concise title in the detected language (5 words or less, no punctuation or quotation)\n\nUser: a")), "librechat")
        # other libraries with the same words, words in the middle, a talk about them, other tasks
        for headers, req in ((js, user(title)), ({}, user(title)), (aio, user("What does this do? " + title)), (aio, {"messages": [{"role": "system", "content": "Be short."}, *user(title)["messages"]]}),
                             (aio, user("### Task:\nRespond to the user query using the provided context")), (aio, {}), (aio, {"messages": [None]})):
            self.assertIsNone(clients.proof(headers, req))

    def test_where_from_says_little_of_the_address(self):
        agent, python = {"User-Agent": "Python/3.11 aiohttp/3.12.15"}, clients.named("python")
        there = clients.origin(b"salt", ("192.0.2.57", 4000), agent, python)
        self.assertEqual((there["place"], len(there["key"]), "192.0" in json.dumps(there)), ("an address that ends in .57", 24, False))
        self.assertEqual(clients.origin(b"salt", ("192.0.2.57", 4001), agent, python), there)                 # another connection
        for salt, address, headers in ((b"other", "192.0.2.57", agent), (b"salt", "192.0.2.58", agent), (b"salt", "192.0.2.57", {"User-Agent": "Python/3.12 aiohttp/3.12.15"}), (b"salt", "192.0.2.57", {**agent, "X-Forwarded-For": "198.51.100.7"})):
            self.assertNotEqual(clients.origin(salt, (address, 1), headers, python)["key"], there["key"])
        self.assertEqual([clients.origin(b"s", (a, 1), h, python)["place"] for a, h in (("127.0.0.1", {}), ("::1", {}), ("2001:db8::ab12", {}), ("127.0.0.1", {"X-Forwarded-For": "198.51.100.7"}))],
                         ["this machine", "this machine", "an address that ends in :ab12", "a proxy"])
        self.assertIsNone(clients.origin(b"s", ("192.0.2.57", 1), {}, clients.named("codex")))                # it said who it is
        self.assertIsNone(clients.origin(b"s", None, {}, python))

    def test_other_is_all_that_is_no_known_client(self):
        self.assertEqual([i for i in clients.NAMES if clients.fits(i, "other")], ["web", "openai", "anthropic", "vercel", "curl", "python", "unknown"])
        self.assertTrue(clients.fits("an id of a later release", "other"))
        self.assertFalse(clients.fits("name:Weather bot", "other"))
        self.assertTrue(clients.fits("python", "python"))

    def test_a_name_given_by_hand(self):
        self.assertEqual([clients.given(x) for x in ("open-webui", "name:  Weather \n bot ", "name:", "name:" + "x" * 41, "name:a\x00b", "python", "nobody", None, 3)], ["open-webui", "name:Weather bot"] + [None] * 7)
        self.assertEqual(clients.named("name:Weather bot"), {"id": "name:Weather bot", "name": "Weather bot", "kind": "named"})


if __name__ == "__main__":
    unittest.main()
