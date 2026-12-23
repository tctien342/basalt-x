"""train/streams.py against the same formulas in plain PyTorch with autograd. BASALT_TRAIN_CARDS=0,1 adds the cards (never beside a running
engine)."""
import os

import pytest
import torch
import torch.nn.functional as F

from train.model import rms_norm
from train.streams import Read

DEVICES = ["cpu"] + ["cuda:" + c for c in os.environ.get("BASALT_TRAIN_CARDS", "").split(",") if c]


def plain(h, norm, down, up, inject, S, eps):
    x = rms_norm(h, norm, eps, h.shape[-1] // S)
    mix = F.linear(F.silu(F.linear(x.to(down.dtype), down).float() / S).to(down.dtype), up)
    read = (torch.sigmoid(mix.float()) * x).unflatten(-1, (S, -1)).mean(-2)
    return read, None if inject is None else 2 * torch.sigmoid(F.linear(x.to(down.dtype), inject).float() / S)


@pytest.mark.parametrize("device", DEVICES)
def test_no_rows(device):
    h = torch.zeros(0, 128, device=device).requires_grad_()
    m = torch.zeros(8, 128, device=device)
    read, back = Read.apply(h, torch.ones(128, device=device), m, m.T, m[:4], 4, 1e-6)
    (read.sum() + back.sum()).backward()
    assert read.shape == (0, 32) and back.shape == (0, 4) and h.grad.shape == h.shape


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype, limit", [(torch.float32, 1e-6), (torch.bfloat16, 1e-3)])
@pytest.mark.parametrize("injects", [True, False])
def test_against_autograd(device, dtype, limit, injects):
    S, n, low = 4, 320, 48
    g = torch.Generator().manual_seed(7)

    def rand(*shape):
        return torch.randn(shape, generator=g)
    h = (rand(3, 50, S * n) * torch.logspace(-3, 3, 50)[:, None]).to(device)         # rows of very different size
    h[1, 4] = 0                                                                      # and one of zeros
    norm = (1 + 0.3 * rand(S * n)).to(device)
    down, up, inject = (m.to(device, dtype) for m in (rand(low, S * n) / 8, rand(S * n, low) / 4, rand(S, S * n) / 8))
    g_read, g_back = rand(3, 50, n).to(device), rand(3, 50, S).to(device)
    got = []
    for f in (plain, Read.apply):
        x = h.clone().requires_grad_()
        out = [t for t in f(x, norm, down, up, inject if injects else None, S, 1e-6) if t is not None]
        torch.autograd.backward(out, [g_read, g_back][:len(out)])
        got.append(out + [x.grad])
    assert len(got[1]) == (3 if injects else 2)
    for a, b in zip(*got):
        apart = ((a - b).norm(dim=-1) / a.norm(dim=-1).clamp_min(1e-30)).max().item()
        print(f"{device} {dtype} {tuple(a.shape)}: worst row {apart:.1e}")
        assert apart <= limit
