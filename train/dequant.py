"""GGUF block formats to float in torch, on the tensor's own device: the formats of a Flash-Next pack.

`tools/ggufq.py` (numpy) is the reference; the tests compare the two bit for bit. The code grids are its grids.
"""
from __future__ import annotations

import functools

import numpy as np
import torch

import ggufq

QTYPE = ggufq.GGMLQuantizationType
Q2_0, NVFP4 = 42, 40                        # Basalt's own ids (tools/gguf_reader.py): not in ggufq
BLOCK = {**{int(k): v for k, v in ggufq.GGML_QUANT_SIZES.items()}, Q2_0: (64, 18), NVFP4: (64, 36)}   # type id: (values, bytes) of a block


@functools.lru_cache(maxsize=None)
def _grid(qtype: int, device: torch.device) -> torch.Tensor:
    """The code grid of an i-quant, [codes, values per code] f32."""
    cls = ggufq._type_traits[QTYPE(qtype)]
    cls.init_grid()
    return torch.from_numpy(np.array(cls.grid[0, 0])).to(device)


@functools.lru_cache(maxsize=None)
def _signs(device: torch.device) -> torch.Tensor:
    """[256, 8]: +1 / -1 for the bits of a sign byte, lowest first."""
    b = torch.arange(256)[:, None] >> torch.arange(8)
    return (1.0 - 2.0 * (b & 1)).to(device)


@functools.lru_cache(maxsize=None)
def _ksigns(device: torch.device) -> torch.Tensor:
    """[128, 8]: the signs of the 7-bit sign codes of IQ2_XXS / IQ3_XXS."""
    k = torch.from_numpy(np.frombuffer(ggufq.IQ2_XXS.ksigns, dtype=np.uint8).copy()).long()
    return _signs(torch.device("cpu"))[k].to(device)


@functools.lru_cache(maxsize=None)
def _nl(device: torch.device) -> torch.Tensor:
    return torch.tensor(ggufq.IQ4_NL.kvalues, dtype=torch.float32, device=device)


def _half(b: torch.Tensor) -> torch.Tensor:
    """fp16 values stored as byte pairs in the last dimension, as f32 [..., n / 2]."""
    return b.contiguous().view(torch.float16).float()


def _nibbles(b: torch.Tensor) -> torch.Tensor:
    """[N, n] bytes -> [N, n, 2]: the low nibble, then the high one."""
    return torch.stack((b & 15, b >> 4), -1)


def _k_scales(s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The eight 6-bit scales and minimums of a Q4_K / Q5_K block from its 12 bytes."""
    d, m, md = s[:, 0:4], s[:, 4:8], s[:, 8:12]
    return (torch.cat((d & 63, (md & 15) | ((d >> 2) & 48)), 1).float(),
            torch.cat((m & 63, (md >> 4) | ((m >> 2) & 48)), 1).float())


def _q4_k(b):
    sc, mn = _k_scales(b[:, 4:16])
    q = _nibbles(b[:, 16:].view(-1, 4, 32)).permute(0, 1, 3, 2).reshape(-1, 8, 32).float()
    return (_half(b[:, 0:2]) * sc)[..., None] * q - (_half(b[:, 2:4]) * mn)[..., None]


def _q5_k(b):
    sc, mn = _k_scales(b[:, 4:16])
    lo = _nibbles(b[:, 48:].view(-1, 4, 32)).permute(0, 1, 3, 2).reshape(-1, 8, 32)
    hi = (b[:, None, 16:48] >> torch.arange(8, device=b.device, dtype=torch.uint8)[:, None]) & 1
    return (_half(b[:, 0:2]) * sc)[..., None] * (lo | (hi << 4)).float() - (_half(b[:, 2:4]) * mn)[..., None]


def _q6_k(b):
    lo = _nibbles(b[:, :128].view(-1, 2, 64)).permute(0, 1, 3, 2).reshape(-1, 256)
    hi = (b[:, 128:192].view(-1, 2, 1, 32) >> torch.tensor([0, 2, 4, 6], device=b.device, dtype=torch.uint8)[:, None]) & 3
    q = (lo | (hi.reshape(-1, 256) << 4)).float() - 32
    return (_half(b[:, 208:210]) * b[:, 192:208].view(torch.int8).float())[..., None] * q.view(-1, 16, 16)


def _q8_0(b):
    return _half(b[:, :2]) * b[:, 2:].view(torch.int8).float()


def _q5_0(b):
    hi = (b[:, 2:6, None] >> torch.arange(8, device=b.device, dtype=torch.uint8)) & 1
    lo = _nibbles(b[:, 6:]).transpose(1, 2).reshape(-1, 32)
    return _half(b[:, :2]) * ((lo | (hi.reshape(-1, 32) << 4)).float() - 16)


def _q2_0(b):
    q = (b[:, 2:, None] >> torch.tensor([0, 2, 4, 6], device=b.device, dtype=torch.uint8)) & 3
    return _half(b[:, :2]) * (q.reshape(-1, 64).float() - 1)


@functools.lru_cache(maxsize=None)
def _fp4(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """The values of the 16 E2M1 codes, and of the 256 scale codes: UE4M3, the top bit ignored and NaN as 0 (ggml's reading)."""
    code = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6])
    x = torch.arange(128)
    scale = torch.ldexp(torch.where(x < 8, x, 8 + x % 8).float(), (x // 8).clamp_min(1) - 10)
    scale[127] = 0
    return code.to(device), scale.repeat(2).to(device)


def _nvfp4(b):
    """Without the matrix's FP32 factor, which lies behind an expert (`Pack.expert_layout`)."""
    code, scale = _fp4(b.device)
    q = _nibbles(b[:, 4:].view(-1, 4, 8)).transpose(2, 3).reshape(-1, 4, 16)
    return scale[b[:, :4].int()][..., None] * code[q.int()]


def _iq4_nl(b):
    return _half(b[:, :2]) * _nl(b.device)[_nibbles(b[:, 2:]).transpose(1, 2).reshape(-1, 32).int()]


def _iq4_xs(b):
    hi = (b[:, 2:4].contiguous().view(torch.int16).int() >> torch.arange(0, 16, 2, device=b.device)) & 3
    sc = (_nibbles(b[:, 4:8]).reshape(-1, 8).int() | (hi << 4)).float() - 32
    q = _nl(b.device)[_nibbles(b[:, 8:].view(-1, 8, 16)).transpose(2, 3).reshape(-1, 8, 32).int()]
    return (_half(b[:, :2]) * sc)[..., None] * q


def _iq2_s(b):
    n = b.shape[0]
    qh = (b[:, 66:74, None] >> torch.tensor([0, 2, 4, 6], device=b.device, dtype=torch.uint8)) & 3
    code = b[:, 2:34].int() | (qh.reshape(n, 32).int() << 8)
    sc = _half(b[:, :2]) * 0.125 * (1 + 2 * _nibbles(b[:, 74:82]).reshape(n, 16).float())
    v = _grid(int(QTYPE.IQ2_S), b.device)[code] * _signs(b.device)[b[:, 34:66].int()]
    return sc[..., None] * v.view(n, 16, 16)


def _iq3_xxs(b):
    n = b.shape[0]
    s = b[:, 66:98].contiguous().view(torch.int32)                       # per 32 values: four 7-bit sign codes, a 4-bit scale
    sc = _half(b[:, :2]) * 0.5 * (0.5 + ((s >> 28) & 15).float())
    sign = _ksigns(b.device)[(s[..., None] >> torch.tensor([0, 7, 14, 21], device=b.device)) & 127]
    v = _grid(int(QTYPE.IQ3_XXS), b.device)[b[:, 2:66].int()]
    return sc[..., None] * (v.view(n, 8, 32) * sign.view(n, 8, 32))


def _iq3_s(b):
    n = b.shape[0]
    qh = (b[:, 66:74, None] >> torch.arange(8, device=b.device, dtype=torch.uint8)) & 1
    code = b[:, 2:66].int() | (qh.reshape(n, 64).int() << 8)
    sc = _half(b[:, :2]) * (1 + 2 * _nibbles(b[:, 106:110]).reshape(n, 8).float())
    v = _grid(int(QTYPE.IQ3_S), b.device)[code].view(n, 8, 32)
    return sc[..., None] * (v * _signs(b.device)[b[:, 74:106].int()].view(n, 8, 32))


_OF = {int(QTYPE.Q4_K): _q4_k, int(QTYPE.Q5_K): _q5_k, int(QTYPE.Q6_K): _q6_k, int(QTYPE.Q8_0): _q8_0, int(QTYPE.Q5_0): _q5_0, Q2_0: _q2_0, NVFP4: _nvfp4,
       int(QTYPE.IQ4_NL): _iq4_nl, int(QTYPE.IQ4_XS): _iq4_xs, int(QTYPE.IQ2_S): _iq2_s,
       int(QTYPE.IQ3_XXS): _iq3_xxs, int(QTYPE.IQ3_S): _iq3_s}
CHUNK = 1 << 17                             # blocks per step: a step's temporaries stay small beside its result


def dequantize(raw: torch.Tensor, qtype: int, shape: tuple[int, ...], dtype=torch.float32) -> torch.Tensor:
    """The values of a tensor's stored bytes (uint8, on any device) as `shape` in `dtype`."""
    if qtype == int(QTYPE.F32):
        return raw.contiguous().view(torch.float32).reshape(shape).to(dtype)
    if qtype == int(QTYPE.F16):
        return raw.contiguous().view(torch.float16).reshape(shape).to(dtype)
    if qtype == int(QTYPE.BF16):
        return raw.contiguous().view(torch.bfloat16).reshape(shape).to(dtype)
    if qtype not in _OF:
        raise ValueError(f"GGUF type {qtype}: no dequantizer")
    values, size = BLOCK[qtype]
    blocks = raw.reshape(-1, size)
    out = torch.empty(blocks.shape[0] * values, dtype=dtype, device=raw.device)
    for i in range(0, blocks.shape[0], CHUNK):
        part = _OF[qtype](blocks[i:i + CHUNK]).reshape(-1)
        out[i * values:i * values + part.numel()] = part
    return out.view(shape)


def row_bytes(qtype: int, n: int) -> int:
    """The stored bytes of a row of n values."""
    values, size = BLOCK[qtype]
    if n % values:
        raise ValueError(f"a row of {n} values is not whole blocks of {values}")
    return n // values * size
