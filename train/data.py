"""Chat rows to token rows with a loss mask, and the deterministic order of micro-batches."""
from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from pathlib import Path

import torch

import tokenizer as reference_tokenizer
from serve.frontend import ChatTemplate
from serve.mini_batch import LEGACY_TOOLS, OLD_TOOL_NAME, TOOL_NAME
from serve.notes import HEADER
from train.model import Batch
from train.pack import Pack

END = "<|im_end|>"
# What only a request to this server has in it: the block of the owner's notes, a note's id, the helper tool. A text made here with them on (tool choice
# "auto") can carry it along, and what is trained is said to everybody.
OWN = re.compile("|".join([re.escape(HEADER.split(".")[0]), r"\bglobal#\d", rf"\b(?:{'|'.join([TOOL_NAME, OLD_TOOL_NAME, *LEGACY_TOOLS.values()])})\b"]))
BUCKET = 512                                # rows sorted by length together: little padding, the order still shuffled


class RowError(ValueError):
    """A row the trainer cannot use; the message says why."""


class Chat:
    """The served model's template and tokenizer, both from the pack."""

    def __init__(self, pack: Pack):
        self.template = ChatTemplate(pack.file.read("tokenizer/chat_template.jinja").decode("utf-8"))
        self.tokenizer = reference_tokenizer.Tokenizer.from_metadata(pack.meta["gguf_kv"])
        kinds = pack.meta["gguf_kv"]["tokenizer.ggml.token_type"]
        control = [t for t, i in self.tokenizer.special_tokens.items() if kinds[i] == 3 or t in ("<think>", "</think>")]
        self.control = re.compile("|".join(re.escape(t) for t in control))

    def encode(self, row: dict) -> tuple[list[int], list[bool]]:
        """(token ids, whether each token is one to learn). Learned: what the model writes in an assistant turn, up to and with its
        end-of-turn token. A conversation without `reasoning_content` is one with thinking off: the empty thinking block is prompt.
        `reasoning_effort` (low, medium, high): the effort that a conversation with thoughts was asked for, which the template says in the prompt."""
        messages = row.get("messages")
        if not isinstance(messages, list) or not messages or not all(isinstance(m, dict) for m in messages):
            raise RowError("no messages")
        for m in messages:
            for text in (m.get("content"), m.get("reasoning_content")):
                if isinstance(text, str) and self.control.search(text):
                    raise RowError("a control token spelled out in a message")
                if text is not None and not isinstance(text, str):
                    raise RowError("content that is not text")
        thinks = any((m.get("reasoning_content") or "").strip() for m in messages if m.get("role") == "assistant")
        options = {"enable_thinking": False} if not thinks else {"reasoning_effort": row["reasoning_effort"]} if row.get("reasoning_effort") else {}
        try:
            whole = self.template.render(messages, row.get("tools"), add_generation_prompt=False, **options)
            spans = []
            for i, m in enumerate(messages):
                if m.get("role") != "assistant":
                    continue
                start = self.template.render(messages[:i], row.get("tools"), add_generation_prompt=True, **options)
                done = self.template.render(messages[:i + 1], row.get("tools"), add_generation_prompt=False, **options)
                stop = done.rindex(END) + len(END)
                if not whole.startswith(start) or not whole.startswith(done[:stop]):
                    raise RowError("the template does not render the turns in order")
                spans.append((len(start), stop))
        except RowError:
            raise
        except Exception as e:                                  # the template refuses a role order, a tool call, ...
            raise RowError(f"template: {e}") from None
        if not any(b - a > len(END) for a, b in spans):
            raise RowError("no assistant answer")
        ids: list[int] = []
        learn: list[bool] = []
        at = 0
        for a, b in [*spans, (len(whole), len(whole))]:
            for text, on in ((whole[at:a], False), (whole[a:b], True)):         # a prompt's and an answer's tokens never merge
                part = self.tokenizer.encode(text, parse_special=True)
                ids += part
                learn += [on] * len(part)
            at = b
        return ids, learn

    def pieces(self, ids: list[int]) -> list[bytes]:
        """Each token's bytes."""
        return [self.tokenizer.token_bytes(i) for i in ids]


@dataclass
class Rows:
    ids: list[torch.Tensor]
    learn: list[torch.Tensor]
    skipped: dict[str, int]
    cut: int                                # rows cut at max_len

    def __len__(self) -> int:
        return len(self.ids)

    @property
    def n_tokens(self) -> int:
        return sum(len(r) for r in self.ids)


def read_rows(path: Path, skipped: dict[str, int], use, check=None) -> None:
    """Gives `use` every row of a .jsonl file, in its order (no file: none), and counts in `skipped` those that are refused, by the reason."""
    if not path.is_file():
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            if check is not None:
                check()
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if OWN.search(line):
                    raise RowError("the server's notes or its helper tool in the text")
                use(row if isinstance(row, dict) else {})
            except json.JSONDecodeError:
                skipped["not JSON"] = skipped.get("not JSON", 0) + 1
            except RowError as e:
                skipped[str(e)] = skipped.get(str(e), 0) + 1


def load_rows(path: Path, chat: Chat, max_len: int, check=None, neutral: bool = False) -> Rows:
    """The usable rows of a .jsonl file, in its order. A row with `"neutral": true` has nothing to learn, the model shall answer as before
    (`neutral`: this job uses them)."""
    out = Rows([], [], {}, 0)

    def use(row: dict) -> None:
        ids, learn = chat.encode(row)
        if row.get("neutral"):
            if not neutral:
                raise RowError("a neutral row: only a job with a KL (`kl`) uses them")
            learn = [False] * len(ids)
            ids, learn = ids[:max_len], learn[:max_len]
        if len(ids) > max_len:
            ids, learn = ids[:max_len], learn[:max_len]
            if not any(learn):
                raise RowError("no assistant token before max_len")
            out.cut += 1
        out.ids.append(torch.tensor(ids))
        out.learn.append(torch.tensor(learn))
    read_rows(path, out.skipped, use, check)
    return out


def plan(rows: Rows, batch_tokens: int, seed: int | None, of: list[int] | None = None) -> list[list[int]]:
    """An epoch's micro-batches as row numbers: every row (of `of`) once, at most `batch_tokens` padded positions (one longer row goes alone).
    `seed` None: in length order (evaluation); else a shuffle that depends on nothing but the seed and the rows' lengths."""
    order = list(range(len(rows)) if of is None else of)
    draw = random.Random(seed)
    if seed is not None:
        draw.shuffle(order)
    size = BUCKET if seed is not None else max(len(order), 1)
    out = []
    for i in range(0, len(order), size):
        batch: list[int] = []
        for r in sorted(order[i:i + size], key=lambda r: -len(rows.ids[r])):
            if batch and (len(batch) + 1) * len(rows.ids[batch[0]]) > batch_tokens:
                out.append(batch)
                batch = []
            batch.append(r)
        out.append(batch)
    if seed is not None:
        draw.shuffle(out)
    return out


def collate(rows: Rows, picked: list[int]) -> Batch:
    n = max(len(rows.ids[r]) for r in picked)
    ids = torch.zeros(len(picked), n, dtype=torch.long)
    labels = torch.full_like(ids, -1)
    for i, r in enumerate(picked):
        t, on = rows.ids[r], rows.learn[r]
        ids[i, :len(t)] = t
        labels[i, :len(t) - 1] = torch.where(on[1:], t[1:], -1)
    return Batch(ids, labels, [len(rows.ids[r]) for r in picked])
