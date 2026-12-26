"""The guard sets of `train.prune`: what the served model itself wrote, with all its experts, to public prompts.
    python -m tools.guards.make <keep folder> <new folder>
Reads prompts.jsonl, replies.jsonl, long/replies.jsonl and SOURCES.json of the KEEP work (tools/keep: prompts of public sets, asked as raw text, so that
nothing of the owner's is in them). Writes `<set>.jsonl` (measured) and `<set>.held.jsonl` (the check), and SOURCES.md."""
from __future__ import annotations

import collections
import hashlib
import json
import sys
from pathlib import Path

SETS = {"vietnamese": ("vietnamese", "english then vietnamese", "document then vietnamese", "roles then vietnamese", "code rules then vietnamese"),
        "tools": ("tools",), "code": ("code",), "knowledge": ("knowledge", "writing")}
LEFT_OUT = {"toolace": "its prompts were written by a model that its card does not name"}
HELD = 3                                    # one row in so many is held back, of every source and with and without thoughts alike: a check of 10 to 15 rows hung on which
OF = {"oasst_en": "oasst", "oasst_vi": "oasst", "include_long": "include", "dolly_qa": "dolly", "dolly_write": "dolly", "roles_long": "roles"}
MIXED = {"document_long": ("pep8", "shellguide"), "rules_long": ("pep8", "shellguide")}


def lines(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def row(prompt: dict, reply: dict) -> dict:
    """The conversation as the trainer reads it. A reply that was cut keeps its open end: its thoughts, or its words."""
    text = reply["text"]
    said = {"role": "assistant", "content": text}
    if prompt["think"]:
        thoughts, _, rest = text.partition("</think>")
        said = {"role": "assistant", "reasoning_content": thoughts.strip("\n"), "content": rest.lstrip("\n")}
    return {"messages": [*prompt["messages"], said], **({"tools": prompt["tools"]} if prompt.get("tools") else {})}


def main(keep: Path, out: Path) -> None:
    prompts = {r["id"]: r for r in lines(keep / "prompts.jsonl")}
    replies = {r["id"]: r for f in ("replies.jsonl", "long/replies.jsonl") for r in lines(keep / f)}     # the long ones are the same prompts' with more room
    sources = json.loads((keep / "SOURCES.json").read_text(encoding="utf-8"))
    out.mkdir(parents=True)
    table, used = [], collections.Counter()
    for name, groups in SETS.items():
        kinds = collections.defaultdict(list)
        for ident, reply in replies.items():
            p = prompts.get(ident)
            if p and p["group"] in groups and p["source"] not in LEFT_OUT and reply["tokens"] >= 8:
                kinds[p["source"], p["think"]].append((hashlib.sha256(ident.encode()).hexdigest(), row(p, reply), reply))
        parts = {"": [], ".held": []}
        for (source, _), found in sorted(kinds.items()):
            for i, (order, one, reply) in enumerate(sorted(found, key=lambda x: x[0])):
                parts[".held" if i % HELD == 0 else ""].append((order, one, reply))
                used[source] += 1
        for part, found in parts.items():
            found.sort(key=lambda x: x[0])
            (out / f"{name}{part}.jsonl").write_text("".join(json.dumps(one, ensure_ascii=False) + "\n" for _, one, _ in found), encoding="utf-8")
            table.append(f"| {name}{part}.jsonl | {len(found)} | {sum(r['prompt_tokens'] for *_, r in found)} | {sum(r['tokens'] for *_, r in found)} | "
                         f"{sum('reasoning_content' in one['messages'][-1] for _, one, _ in found)} | {sum(r['finish'] == 'length' for *_, r in found)} |")
    text = ["# Guard sets", "", "Texts that `train.prune` measures and checks beside the owner's rows, so that a list does not break them. No row is the owner's.", "",
            "**Answers**: written by the served open-weight model itself (Qwen3.8-Flash-Next, the pack Qwen3.8-FN-UD-IQ4_XS-Q8PLE) on 2026-12-25 and 26, with all 512 experts, "
            "the server's own sampling, at most 400 tokens (some 2,500). No other model wrote an answer. An answer that was cut stays cut.",
            "", "| file | rows | prompt tokens | answer tokens | rows with thoughts | cut |", "|---|---|---|---|---|---|", *table, "",
            "**Prompts**: public sets, some put into a short frame (\"Complete this Python function.\") or behind a long text by `tools/keep/prompts.py`.", "",
            "| source | rows | set, revision, file | licence | prompts written by |", "|---|---|---|---|---|"]
    for source, n in sorted(used.items()):
        for key in MIXED.get(source, (OF.get(source, source),)):
            s = sources[key]
            text.append(f"| {source} | {n} | {s['repo']} `{s['revision'][:12]}` {s['file']} | {s['licence']} | {s['written_by']} |")
    text += ["", "Left out: " + "; ".join(f"{k} ({why})" for k, why in LEFT_OUT.items()) + "; mathematics (no guard set asks for it).", "",
             f"Held back for the check: one row in {HELD} of every source, with and without thoughts alike. Made by `tools/guards/make.py`."]
    (out / "SOURCES.md").write_text("\n".join(text) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
