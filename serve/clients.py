"""Which client sent a request: a header that names it, else the first words of its system prompt or its tools, else what its HTTP library says of itself.

Every rule is from the client's own source, named beside it, read on 2026-12-31. Order matters: forks before what they come from, and some pose as another one. Only the id, name, kind and a plain version are kept, never a header.
Some say only the name of their library. What they are is then known of the address and user-agent they come from (`origin`): by a request that only one
client writes (`proof`), or because the owner named it; serve/request_log.py keeps that. Stdlib only."""
from __future__ import annotations

import hashlib
import hmac
import re

from serve.security import loopback_peer, peer_of

# id: (name, kind). The page has a logo for these ids (ui/src/features/requests/logos)
NAMES = {
    "claude-code": ("Claude Code", "harness"), "claude-agent-sdk": ("Claude Agent SDK", "harness"), "codex": ("Codex", "harness"), "opencode": ("OpenCode", "harness"), "pi": ("Pi", "harness"), "omp": ("omp", "harness"),
    "crush": ("Crush", "harness"), "goose": ("Goose", "harness"), "cline": ("Cline", "harness"), "roo": ("Roo Code", "harness"), "kilo": ("Kilo Code", "harness"),
    "copilot": ("GitHub Copilot", "harness"), "kimi": ("Kimi Code", "harness"), "qwen": ("Qwen Code", "harness"), "grok": ("Grok", "harness"),
    "open-webui": ("Open WebUI", "web"), "librechat": ("LibreChat", "web"), "lobechat": ("LobeHub", "web"), "anythingllm": ("AnythingLLM", "web"), "sillytavern": ("SillyTavern", "web"), "web": ("A web page", "web"),
    "openai": ("OpenAI SDK", "sdk"), "anthropic": ("Anthropic SDK", "sdk"), "vercel": ("Vercel AI SDK", "sdk"), "curl": ("curl", "sdk"), "python": ("Python", "sdk"),
    "console": ("Basalt-X", "console"), "own": ("The engine", "own"), "unknown": ("Unknown client", "unknown"),
}
_V = r"v?(?P<v>\d[\w.+-]*)"
# (id, header, how its value begins); a header that ends with "-" stands for all that begin so
_HEADERS = [(who, name, re.compile(rule, re.I)) for who, name, rule in (
    ("omp", "user-agent", rf"omp/{_V}"),                                # can1357/oh-my-pi utils/dirs.ts; sends X-Claude-Code-Session-Id too: that header says nothing by itself
    ("pi", "user-agent", rf"pi(/{_V}|$)"),                              # earendil-works/pi ai/utils/identity.ts
    ("qwen", "user-agent", rf"QwenCode/{_V}"),                          # QwenLM/qwen-code openaiContentGenerator/provider/default.ts
    ("kilo", "user-agent", rf"(Kilo-Code|kilo)/([a-z]+/)?{_V}"),        # Kilo-Org/kilocode llm/request.ts, installation/index.ts; built on OpenCode, before that on Roo
    ("kilo", "x-title", r"Kilo Code$"),
    ("roo", "user-agent", rf"(RooCode|roo-code)/{_V}"),                 # RooCodeInc/Roo-Code api/providers/constants.ts, openai-native.ts
    ("roo", "x-title", r"Roo Code$"),
    ("cline", "user-agent", rf"Cline/{_V}"),                            # cline/cline llms/providers/request-headers.ts: to its own service; else only its prompt tells
    ("cline", "x-title", r"Cline$"),
    ("opencode", "user-agent", rf"opencode/([a-z]+/)?{_V}"),            # anomalyco/opencode 1.x session/llm/request.ts, 2.x session/model-request.ts
    ("opencode", "x-opencode-session-id", ""),
    ("claude-agent-sdk", "user-agent", rf"claude-cli/.*\bagent-sdk/{_V}"),       # @anthropic-ai/claude-code cli.js
    ("claude-code", "user-agent", rf"claude-cli/{_V}"),
    ("codex", "user-agent", rf"codex[\w -]*/{_V}"),                     # openai/codex login/src/auth/default_client.rs; "codex_exec", "codex-tui", "Codex Desktop"
    ("codex", "originator", r"codex"), ("codex", "x-codex-", ""),       # core/src/responses_metadata.rs
    ("crush", "user-agent", rf"Charm-Crush/{_V}"),                      # charmbracelet/crush internal/agent/agent.go
    ("goose", "user-agent", rf"goose/{_V}"),                            # aaif-goose/goose providers/init.rs
    ("copilot", "user-agent", rf"GitHubCopilotChat/{_V}"),              # microsoft/vscode extensions/copilot nodeFetcher.ts
    ("kimi", "user-agent", rf"(kimi-code-cli|KimiCLI)/{_V}"),           # MoonshotAI/kimi-code constant/app.ts, kimi-cli constant.py
    ("grok", "user-agent", rf"(grok-pager/\S+ )?grok-shell/{_V}"),      # xai-org/grok-build xai-grok-sampler/src/client.rs
    ("grok", "x-grok-client-identifier", ""),
    ("open-webui", "x-openwebui-", ""),                                 # open-webui backend env.py: only when its admin has it send them; by default nothing tells it
    ("open-webui", "x-title", r"Open WebUI$"),                          # utils/headers.py
    ("librechat", "x-title", r"LibreChat$"),                            # LibreChat endpoints/openai/config.ts: to some services; by default nothing tells it
    ("lobechat", "user-agent", rf"lobehub/{_V}"),                       # lobehub anthropicCompatible/index.ts
    ("lobechat", "x-client", r"LobeHub$"),                              # providers/newapi/index.ts
    ("anythingllm", "user-agent", rf"AnythingLLM/{_V}"),                # Mintplex-Labs/anything-llm AiProviders/genericOpenAi/index.js
    ("sillytavern", "user-agent", r"SillyTavern$"), ("sillytavern", "x-title", r"SillyTavern$"),      # SillyTavern src/constants.js
)]
# asked last: a library, not who uses it. The two SDKs' _base_client.py and client.ts, vercel/ai provider-utils/src/post-to-api.ts
_LIBRARIES = [(who, "user-agent", re.compile(rule, re.I)) for who, rule in (
    ("openai", rf"(Async|Azure|AsyncAzure)?OpenAI/\w+ {_V}"), ("anthropic", rf"(Async)?Anthropic/\w+ {_V}"), ("vercel", rf".*?\bai-sdk[-/][\w-]+/{_V}"), ("curl", rf"curl/{_V}"),
    ("python", rf"(python-requests|python-httpx|Python-urllib|Python)/{_V}"), ("web", r"Mozilla/"),
)]
# what a system prompt says near its beginning
_WORDS = (
    ("qwen", "You are Qwen Code, an interactive CLI agent"),
    ("pi", "operating inside pi, a coding agent harness"), ("pi", "running inside pi, a coding agent harness"), ("pi", "running inside Pi-Bolt, a build of pi"), ("omp", "You are omp's trusted coding assistant."),
    ("claude-code", "x-anthropic-billing-header: cc_version="), ("claude-code", "You are Claude Code, Anthropic's official CLI for Claude."), ("claude-agent-sdk", "You are a Claude agent, built on Anthropic's Claude Agent SDK."),
    ("codex", "You are Codex, an agent based on"), ("codex", "You are a coding agent running in the Codex CLI"),
    ("kilo", "You are Kilo, "), ("opencode", "You are OpenCode, the best coding agent"), ("opencode", "You are opencode, an interactive CLI tool"), ("opencode", "You are an AI agent running in OpenCode,"),
    ("crush", "You are Crush, a powerful AI Assistant that runs in the CLI."), ("goose", "You are a general-purpose AI agent called goose"),
    ("cline", "You are Cline, a"), ("roo", "You are Roo, "), ("copilot", "You are an expert AI programming assistant, working with a user in the VS Code editor."), ("copilot", "You are the GitHub Copilot CLI, "),
    ("kimi", "You are Kimi Code CLI, "), ("grok", "You are Grok released by xAI."), ("grok", "You are Grok CLI in Agent mode"), ("lobechat", "You are Lobe, an AI Agent"),
)
# What a client asks for by itself, as the only message, by default: (id, its library's user-agent, how the message begins). Both have to fit: others have copied some of the words (IsaacThoman/pulpo).
_ASKS = (
    # open-webui backend config.py DEFAULT_*_GENERATION_PROMPT_TEMPLATE for titles, tags, follow-ups and searches, the same from v0.5.20 to v0.14.3 but for the variants here; routers/openai.py asks with aiohttp and adds no user-agent
    ("open-webui", re.compile(r"\baiohttp/", re.I), re.compile(r"### Task:\s+(Generate a concise(, 3-5 word)? title (with an emoji )?summarizing the chat history\.|Generate 1-3 broad tags categorizing the main themes of the chat history,"
                                                               r"|Suggest 3-5 relevant follow-up questions or prompts |Predict 3-5 useful messages this user might naturally send next |Analyze the chat history to determine the necessity of generating search queries,)")),
    # LibreChat-AI/agents src/utils/title.ts, both ways of asking; only where the admin has turned titles on (titleConvo)
    ("librechat", re.compile(r"\blangchainjs|\bOpenAI/JS ", re.I), re.compile(r"Provide a concise, 5-word-or-less title for the conversation, using title case conventions\. Only return the title itself\.|Analyze this conversation and provide:\s+1\. The detected language of the conversation\s+2\. A concise title in the detected language")),
)
OWN_NAME = "name:"              # an id that begins so is a name the owner gave
_NEAR = 6000                    # characters of the system prompt that are looked at
# tools that only one client has together
_TOOLS = (("codex", {"exec_command", "write_stdin", "update_plan"}), ("cline", {"run_commands", "submit_and_exit", "search_codebase"}), ("cline", {"replace_in_file", "plan_mode_respond"}),
          ("roo", {"apply_diff", "switch_mode", "new_task"}), ("copilot", {"replace_string_in_file", "run_in_terminal", "manage_todo_list"}), ("copilot", {"report_intent", "fetch_copilot_cli_documentation"}),
          ("crush", {"agentic_fetch", "sourcegraph", "multiedit"}))


def named(ident: str, version: str | None = None) -> dict:
    name, kind = (ident[len(OWN_NAME):], "named") if ident.startswith(OWN_NAME) else NAMES.get(ident, (ident, "unknown"))
    return {"id": ident, "name": name, "kind": kind, **({"version": version[:24]} if version else {})}


OTHER = "other"                 # asked for in the place of an id: all that are no known client


def is_other(ident: str) -> bool:
    """Whether nothing but a library, or nothing at all, is known of it."""
    return ident == "web" or named(ident)["kind"] in ("sdk", "unknown")


def fits(ident: str, asked: str) -> bool:
    """Whether a list asked for `asked` has the client `ident`."""
    return ident == asked or asked == OTHER and is_other(ident)


def known(idents) -> list[dict]:
    """Each of them once, for a list that counts clients by their id. `other`: they stand there together."""
    return [{**named(i), **({"other": True} if is_other(i) else {})} for i in sorted(set(idents))]


def _by_headers(rules, headers: dict) -> dict | None:
    for who, name, rule in rules:
        for value in [v for k, v in headers.items() if k.startswith(name)] if name[-1] == "-" else [headers[name]] if name in headers else ():
            if m := rule.match(value):
                return named(who, m.groupdict().get("v"))
    return None


def _words(content) -> str:
    if isinstance(content, str):
        return content[:_NEAR]
    return "\n".join(p["text"][:_NEAR] for p in content[:8] if isinstance(p, dict) and isinstance(p.get("text"), str))[:_NEAR] if isinstance(content, list) else ""


def _by_text(req: dict) -> str | None:
    system = _words(req.get("system")) or _words(req.get("instructions"))
    for m in next((x[:4] for x in (req.get("messages"), req.get("input")) if isinstance(x, list)), []):
        if isinstance(m, dict) and m.get("role") in ("system", "developer"):
            system += "\n" + _words(m.get("content"))
    for who, words in _WORDS if system else ():
        if words in system:
            return who
    tools = {(t.get("function") or t).get("name") for t in req.get("tools") or () if isinstance(t, dict) and isinstance(t.get("function") or t, dict)} if isinstance(req.get("tools"), list) else ()
    return next((who for who, own in _TOOLS if own <= tools), None) if tools else None


def of(headers, req: dict) -> dict:
    """The client of a request: {id, name, kind[, version]}. `headers`: anything with items()."""
    try:
        said = {k.lower(): str(v).strip() for k, v in headers.items()}
        if req.get("console") is True or said.get("sec-fetch-site") == "same-origin":      # this server's own page
            return named("console")
        got = _by_headers(_HEADERS, said)
        if got and got["id"] == "claude-code" and got.get("version", "").startswith("0.") and "x-claude-code-session-id" not in said:
            got = named("qwen", got["version"])                         # Qwen Code calls itself so to a server of the Anthropic API
        if got and got["id"] != "claude-code":
            return got
        who = _by_text(req)
        if got:                                                         # with a sign-in of Claude, Pi and omp send its user-agent as well: their prompt tells
            return named(who) if who in ("pi", "omp", "qwen") else got
        return named(who) if who else _by_headers(_LIBRARIES, said) or named("web" if "origin" in said or "http-referer" in said else "unknown")
    except (AttributeError, TypeError, ValueError):                     # a strange request is answered or refused by others
        return named("unknown")


def origin(salt: bytes, peer, headers, who: dict) -> dict | None:
    """Where a request came from whose client says only its library, or nothing: {key, place}. `key`: a keyed digest of the address and the user-agent; `place`: what the page may say of the address."""
    if who["kind"] not in ("sdk", "unknown") and who["id"] != "web" or not (address := peer_of(peer)):
        return None
    passed = (headers.get("X-Forwarded-For") or "").strip()
    place = "a proxy" if passed else "this machine" if loopback_peer(address) else "an address that ends in " + re.search(r"[.:]?[^.:]*$", address)[0]
    return {"key": hmac.new(salt, "\n".join((address, passed, headers.get("User-Agent") or "")).encode("utf-8", "surrogatepass"), hashlib.sha256).hexdigest()[:24], "place": place}


def proof(headers, req: dict) -> str | None:
    """The client that alone writes such a request, else None."""
    messages = next((x for x in (req.get("messages"), req.get("input")) if isinstance(x, list)), [])
    if len(messages) != 1 or not isinstance(messages[0], dict) or messages[0].get("role") != "user":
        return None
    agent, text = headers.get("User-Agent") or "", _words(messages[0].get("content")).lstrip()
    return next((who for who, library, words in _ASKS if library.search(agent) and words.match(text)), None)


def choices() -> list[dict]:
    """The clients that a request can be named as by hand."""
    return sorted((named(i) for i, (_, kind) in NAMES.items() if kind in ("harness", "web") and i != "web"), key=lambda w: w["name"].casefold())


def given(client) -> str | None:
    """The id for a name given by hand: a known client's, or `name:` and one of the owner's own; None when it is neither."""
    if not isinstance(client, str):
        return None
    if client in {w["id"] for w in choices()}:
        return client
    name = " ".join(client[len(OWN_NAME):].split()) if client.startswith(OWN_NAME) else ""
    return OWN_NAME + name if 0 < len(name) <= 40 and name.isprintable() else None


def by_text(record: dict | None) -> str:
    """The client's id of a request that was kept without it (serve/request_log.py), from its text."""
    import json
    record = record or {}
    try:
        req = json.loads(record.get("input") or "{}")
    except ValueError:                                                  # it was cut: its tools are kept beside it
        req = {}
    req = req if isinstance(req, dict) else {}
    return "console" if req.get("console") is True else _by_text({**req, "tools": record.get("tools")}) or "unknown"
