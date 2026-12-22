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
GROUPS = {"attention": ATTENTION, "gdn": GDN}
PREFIX = "base_model.model.model.language_model.layers.{layer}.{block}.{name}.lora_{ab}.weight"


def widths(cfg: Config, name: str) -> tuple[int, int]:
    """(inputs, outputs) of a target."""
    d, heads, kv = cfg.n_embd, cfg.n_head * cfg.head_dim, cfg.n_head_kv * cfg.head_dim
    v = cfg.v_heads * cfg.gdn_head
    return {"q_proj": (d, 2 * heads), "k_proj": (d, kv), "v_proj": (d, kv), "o_proj": (heads, d),
            "in_proj_qkv": (d, 2 * cfg.k_heads * cfg.gdn_head + v), "in_proj_z": (d, v), "in_proj_a": (d, cfg.v_heads),
            "in_proj_b": (d, cfg.v_heads), "out_proj": (v, d)}[name]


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
        for l in range(cfg.n_layers):
            for name in GROUPS["attention" if cfg.is_attn(l) else "gdn"] if ("attention" if cfg.is_attn(l) else "gdn") in groups else ():
                n_in, n_out = widths(cfg, name)
                bound = 1 / math.sqrt(n_in)                                         # kaiming_uniform_(a=sqrt(5))
                a = (torch.rand(rank, n_in, generator=draw) * 2 - 1) * bound
                self.p[l, name] = (a.to(split[l]).requires_grad_(), torch.zeros(n_out, rank, device=split[l], requires_grad=True))

    def delta(self, layer: int, name: str, x: torch.Tensor) -> torch.Tensor | None:
        ab = self.p.get((layer, name))
        if ab is None:
            return None
        x = x.float()
        if self.dropout > 0 and self.drop_key is not None:
            seed = ((self.drop_key * 1009 + layer * 16 + (ATTENTION + GDN).index(name)) * 8 + (x.device.index or 0)) & (2 ** 63 - 1)
            draw = torch.Generator(x.device).manual_seed(seed)
            x = x * (torch.rand(x.shape, generator=draw, device=x.device) >= self.dropout) / (1 - self.dropout)
        a, b = (t.to(x.device) for t in ab)                                         # the gradient comes back to where the weight lives
        return (x @ a.T) @ b.T * self.scale

    def parameters(self) -> list[torch.Tensor]:
        return [t for ab in self.p.values() for t in ab]

    def tensors(self) -> dict[str, torch.Tensor]:
        """The weights under their PEFT names, in RAM."""
        out = {}
        for (layer, name), ab in self.p.items():
            block = "self_attn" if name in ATTENTION else "linear_attn"
            for t, which in zip(ab, "AB"):
                out[PREFIX.format(layer=layer, block=block, name=name, ab=which)] = t.detach().cpu().clone()
        return out

    @torch.no_grad()
    def load(self, tensors: dict[str, torch.Tensor]) -> None:
        mine = self.tensors()
        if set(mine) != set(tensors) or any(mine[k].shape != tensors[k].shape for k in mine):
            raise ValueError("the saved LoRA has other targets or another rank than this job")
        flat = iter(self.parameters())
        for k in mine:
            next(flat).copy_(tensors[k])

    def save_peft(self, folder: Path, base: str) -> None:
        """A PEFT folder, complete or absent: adapter_config.json and adapter_model.safetensors."""
        folder.mkdir(parents=True, exist_ok=True)
        names = [n for g in self.groups for n in GROUPS[g]]
        conf = {"peft_type": "LORA", "task_type": "CAUSAL_LM", "base_model_name_or_path": base, "r": self.rank,
                "lora_alpha": self.alpha, "lora_dropout": self.dropout, "target_modules": names, "bias": "none",
                "fan_in_fan_out": False, "inference_mode": True, "modules_to_save": None, "use_dora": False, "use_rslora": False}
        tmp = folder / "adapter_model.safetensors.tmp"
        save_file(self.tensors(), str(tmp), metadata={"format": "pt"})
        os.replace(tmp, folder / "adapter_model.safetensors")
        (folder / "adapter_config.json").write_text(json.dumps(conf, indent=1), encoding="utf-8")

    def load_peft(self, folder: Path) -> None:
        self.load(load_file(str(folder / "adapter_model.safetensors")))
