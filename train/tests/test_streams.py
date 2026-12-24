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


def case(device, dtype, rows, n, low, injects):
    S, g = 4, torch.Generator().manual_seed(7)

    def rand(*shape):
        return torch.randn(shape, generator=g)
    h = (rand(rows, S * n) * torch.logspace(-3, 3, rows)[:, None]).to(device)        # rows of very different size
    h[4] = 0                                                                         # and one of zeros
    scale = (320 / n) ** 0.5 / 8
    mats = [m.to(device, dtype) for m in (rand(low, S * n) * scale, rand(S * n, low) / 4, rand(S, S * n) * scale)]
    return h, (1 + 0.3 * rand(S * n)).to(device), mats if injects else [*mats[:2], None], [rand(rows, n).to(device), rand(rows, S).to(device)]


def passes(f, h, norm, mats, grads):
    x = h.clone().requires_grad_()
    out = [t for t in f(x, norm, *mats, 4, 1e-6) if t is not None]
    torch.autograd.backward(out, grads[:len(out)])
    return [*out, x.grad]


def apart(got, true):
    """Each row's distance from the true one, relative to its size."""
    return (got.double() - true).norm(dim=-1) / true.double().norm(dim=-1).clamp_min(1e-30)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("injects", [True, False])
def test_f32_against_autograd(device, injects):
    of = case(device, torch.float32, 150, 320, 48, injects)
    a, b = passes(plain, *of), passes(Read.apply, *of)
    assert len(a) == len(b) == (3 if injects else 2)
    for x, y in zip(a, b):
        worst = apart(y, x).max().item()
        print(f"{device} f32 {tuple(x.shape)}: worst row {worst:.1e}")
        assert worst <= 1e-6


@pytest.mark.parametrize("device", DEVICES)
def test_inject_of_another_dtype(device):
    """bf16 down and up beside an f32 inject matrix: no further from f32 than with all three in bf16."""
    h, norm, mats, grads = case(device, torch.bfloat16, 1000, 320, 48, True)
    true = passes(plain, h, norm, [m.float() for m in mats], grads)
    one, two = passes(Read.apply, h, norm, mats, grads), passes(Read.apply, h, norm, [*mats[:2], mats[2].float()], grads)
    for x, y, z in zip(true, one, two):
        assert apart(z, x).median() <= 1.05 * apart(y, x).median()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("n, low", [(320, 48), (2560, 64)])
def test_bf16_is_as_near_to_f32_as_autograd(device, n, low):
    """With bf16 products both ways round, each in its own order, so they are compared with the f32 result of the same (bf16) matrices, not
    with each other. Over many rows: the single worst of them is chance, it is only shown."""
    h, norm, mats, grads = case(device, torch.bfloat16, 8000 if device != "cpu" else 1000, n, low, True)
    true = passes(plain, h, norm, [m.float() for m in mats], grads)
    old, new = passes(plain, h, norm, mats, grads), passes(Read.apply, h, norm, mats, grads)
    far = []
    for name, t, a, b in zip(("read", "back", "gradient"), true, old, new):
        between, a, b = apart(b, a), apart(a, t), apart(b, t)
        size = [(x.square().mean().sqrt().item(), x.float().quantile(0.99).item(), x.max().item()) for x in (a, b)]
        print(f"{device} bf16 width 4 x {n}, {name}: from f32, plain / kernels: mean square {size[0][0]:.2e} / {size[1][0]:.2e}, 99 % of rows {size[0][1]:.2e} / {size[1][1]:.2e}, "
              f"worst {size[0][2]:.2e} / {size[1][2]:.2e}; kernels from plain, worst {between.max().item():.2e}")
        far += [(name, k, q, p) for k, p, q in zip(("mean square", "99 %"), *size) if q > 1.1 * p]
    assert not far

