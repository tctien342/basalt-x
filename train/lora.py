"""The LoRA layers of a training run and their PEFT folder (what the server's library takes: serve/engine/lora.py)."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from train.pack import Config

ATTENTION = ("q_proj", "k_proj", "v_proj", "o_proj")
GDN = ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj")
SHARED = ("gate_proj", "up_proj", "down_proj")
HEAD = -1, "lm_head"                                            # its key: a target of no layer
GROUPS = {"attention": ATTENTION, "gdn": GDN, "shared_expert": SHARED, "lm_head": HEAD[1:]}
BLOCKS = {**dict.fromkeys(ATTENTION, "self_attn"), **dict.fromkeys(GDN, "linear_attn"), **dict.fromkeys(SHARED, "mlp.shared_expert")}
ORDER = ATTENTION + GDN + SHARED + HEAD[1:]                     # numbers for the dropout's seeds


def widths(cfg: Config, name: str) -> tuple[int, int]:
    """(inputs, outputs) of a target."""
    d, heads, kv = cfg.n_embd, cfg.n_head * cfg.head_dim, cfg.n_head_kv * cfg.head_dim
    v = cfg.v_heads * cfg.gdn_head
    return {"q_proj": (d, 2 * heads), "k_proj": (d, kv), "v_proj": (d, kv), "o_proj": (heads, d),
            "in_proj_qkv": (d, 2 * cfg.k_heads * cfg.gdn_head + v), "in_proj_z": (d, v), "in_proj_a": (d, cfg.v_heads),
            "in_proj_b": (d, cfg.v_heads), "out_proj": (v, d), "gate_proj": (d, cfg.n_ff), "up_proj": (d, cfg.n_ff),
            "down_proj": (cfg.n_ff, d), "lm_head": (d, cfg.n_vocab)}[name]


def stem(layer: int, name: str) -> str:
    """A target's PEFT name."""
    return "base_model.model." + ("lm_head" if (layer, name) == HEAD else f"model.language_model.layers.{layer}.{BLOCKS[name]}.{name}")


class Lora:
    """y += scale * B(A(dropout(x))) on each target, f32; A as PEFT draws it (kaiming uniform), B zero."""

    def __init__(self, cfg: Config, split: list, rank: int, alpha: float, groups=("attention", "gdn"), dropout: float = 0.0, seed: int = 0):
        unknown = set(groups) - set(GROUPS)
        if unknown or not groups:
            raise ValueError(f"targets: {sorted(unknown) or 'none'}; the trainer has {sorted(GROUPS)}")
        if rank < 1:
            raise ValueError("rank: 1 or more")
        self.cfg, self.rank, self.alpha, self.groups, self.dropout = cfg, rank, float(alpha), tuple(groups), float(dropout)
        self.scale = self.alpha / rank
        self.drop_key: int | None = None    # set for a training micro-batch: the same masks in a layer's two passes
        draw = torch.Generator().manual_seed(seed)
        self.p: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]] = {}
        self.copies: list[dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]]] = []
        keys = [(l, name) for l in range(cfg.n_layers) for g in ("attention" if cfg.is_attn(l) else "gdn", "shared_expert") if g in groups
                for name in GROUPS[g]]
        for l, name in keys + [HEAD] * ("lm_head" in groups):
            n_in, n_out = widths(cfg, name)
            bound = 1 / math.sqrt(n_in)                                             # kaiming_uniform_(a=sqrt(5))
            a = (torch.rand(rank, n_in, generator=draw) * 2 - 1) * bound
            self.p[l, name] = (a.to(split[l]).requires_grad_(), torch.zeros(n_out, rank, device=split[l], requires_grad=True))

    def share(self, devices: list) -> None:
        """Copies of the weights for a micro-batch, one set for each part of its rows. A thread computes with its own leaves only: two threads
        on one leaf can stop for good in PyTorch: the one with the leaf's mutex wants the GIL (`grad_accumulator`), the other has the GIL
        and wants the mutex (`fw_grad`)."""
        self.copies = [{k: tuple(t.detach().to(d, copy=True).requires_grad_() for t in ab) for k, ab in self.p.items()} for d in devices]

    @torch.no_grad()
    def gather(self) -> None:
        """Adds the copies' gradients to the weights', in the order of the parts."""
        for mine in self.copies:
            for k, ab in self.p.items():
                for t, c in zip(ab, mine[k]):
                    if c.grad is not None:
                        g = c.grad.to(t.device)
                        t.grad = g if t.grad is None else t.grad.add_(g)
                        c.grad = None

    def delta(self, layer: int, name: str, x: torch.Tensor, part: int, piece: int = 0) -> torch.Tensor | None:
        """What a target adds for the inputs x of a part; `piece`: which of the chunks its rows come in, each with a dropout of its own."""
        ab = self.copies[part].get((layer, name))
        if ab is None:
            return None
        x = x.float()
        if self.dropout > 0 and self.drop_key is not None:
            seed = ((self.drop_key * 1009 + layer % (self.cfg.n_layers + 1) * 16 + ORDER.index(name)) * 8 + (x.device.index or 0) + piece * 1_000_003) & (2 ** 63 - 1)
            draw = torch.Generator(x.device).manual_seed(seed)
            x = x * (torch.rand(x.shape, generator=draw, device=x.device) >= self.dropout) / (1 - self.dropout)
        a, b = ab
        return (x @ a.T) @ b.T * self.scale

    def room(self, devices: list) -> list[int]:
        """Bytes a step takes on each device for this LoRA beside the weights: the gradients of the part's copies, then the gradients and
        the two moments of the optimizer of the weights that live there."""
        size = {k: sum(t.nbytes for t in ab) for k, ab in self.p.items()}
        return [sum(size.values()) + 3 * sum(n for k, n in size.items() if self.p[k][0].device == d) for d in devices]

    def parameters(self) -> list[torch.Tensor]:
        return [t for ab in self.p.values() for t in ab]

    def largest(self, grads: list[torch.Tensor], texts: dict[int, torch.Tensor]) -> str:
        """Which modules most of a gradient lies in."""
        size = {key: sum(float(g.float().square().sum()) for g in grads[2 * i:2 * i + 2]) for i, key in enumerate(self.p)}
        whole = max(sum(size.values()), 1e-300)
        return ", ".join(f"layer {l} {name} ({size[l, name] / whole:.0%} of its square)" for l, name in sorted(size, key=size.get, reverse=True)[:3])

    def tensors(self) -> dict[str, torch.Tensor]:
        """The weights under their PEFT names, in RAM."""
        out = {}
        for (layer, name), ab in self.p.items():
            for t, which in zip(ab, "AB"):
                out[f"{stem(layer, name)}.lora_{which}.weight"] = t.detach().cpu().clone()
        return out

    @torch.no_grad()
    def load(self, tensors: dict[str, torch.Tensor]) -> None:
        mine = self.tensors()
        if set(mine) != set(tensors) or any(mine[k].shape != tensors[k].shape for k in mine):
            raise ValueError("the saved LoRA has other targets or another rank than this job")
        flat = iter(self.parameters())
        for k in mine:
            next(flat).copy_(tensors[k])

    FILES = ("adapter_config.json", "adapter_model.safetensors")

    def export(self, folder: Path, base: str) -> None:
        """A PEFT folder, complete or absent: adapter_config.json and adapter_model.safetensors."""
        folder.mkdir(parents=True, exist_ok=True)
        names = [("shared_expert." if g == "shared_expert" else "") + n for g in self.groups for n in GROUPS[g]]
        conf = {"peft_type": "LORA", "task_type": "CAUSAL_LM", "base_model_name_or_path": base, "r": self.rank,
                "lora_alpha": self.alpha, "lora_dropout": self.dropout, "target_modules": names, "bias": "none",
                "fan_in_fan_out": False, "inference_mode": True, "modules_to_save": None, "use_dora": False, "use_rslora": False}
        tmp = folder / "adapter_model.safetensors.tmp"
        save_file(self.tensors(), str(tmp), metadata={"format": "pt"})
        os.replace(tmp, folder / "adapter_model.safetensors")
        (folder / "adapter_config.json").write_text(json.dumps(conf, indent=1), encoding="utf-8")

    def start_from(self, folder: Path) -> None:
        self.load(load_file(str(folder / "adapter_model.safetensors")))
