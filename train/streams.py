"""A block's input read from the residual streams (the hyper-connection), with a backward pass by hand: the streams are 40 KB a token, and
autograd over single operators reads and writes them some sixty times. The passes over them are src/train/streams.cu, on a card and on the
CPU; the matrix products are PyTorch's."""
from __future__ import annotations

import ctypes as C
import functools

import torch
import torch.nn.functional as F

from train.experts import LIBRARY


class _Rows(C.Structure):
    _fields_ = [("T", C.c_int64), ("S", C.c_int32), ("n", C.c_int32), ("eps", C.c_float), ("bf16", C.c_int32), ("device", C.c_int32),
                ("stream", C.c_void_p)]


@functools.cache
def _library() -> C.CDLL:
    lib = C.CDLL(str(LIBRARY))
    for name, tensors in (("norm", 3), ("read", 4), ("mix_back", 5), ("back", 7)):
        fn = getattr(lib, "bt_streams_" + name)
        fn.restype, fn.argtypes = C.c_int, (C.POINTER(_Rows),) + (C.c_void_p,) * tensors
    return lib


def _call(name: str, of: tuple, dtype: torch.dtype, *tensors) -> None:
    """Queued on the stream PyTorch uses at this moment, so in order with its own work on these tensors."""
    dev, bf16 = tensors[0].device, dtype == torch.bfloat16
    if of[0] == 0:
        return                              # a part of a micro-batch without a position to learn
    if not all(t is None or t.is_contiguous() for t in tensors):
        raise ValueError("the streams' passes need contiguous tensors")
    fn, at = getattr(_library(), "bt_streams_" + name), [None if t is None else t.data_ptr() for t in tensors]
    if dev.type == "cuda":
        with torch.cuda.device(dev):
            status = fn(_Rows(*of, bf16, dev.index, torch.cuda.current_stream(dev).cuda_stream), *at)
    else:
        status = fn(_Rows(*of, bf16, -1, None), *at)
    if status != 0:
        raise RuntimeError(f"bt_streams_{name}: CUDA error {status}")


class Read(torch.autograd.Function):
    """(read [.., n], back [.., S] or None) of h [.., S n] f32: x = rms_norm of each stream times `norm`, read = the mean over the streams of
    sigmoid(up silu(down x / S)) x, back = 2 sigmoid(inject x / S). The matrices are frozen; down and up have one dtype, their products too,
    and inject may have another."""

    @staticmethod
    def forward(ctx, h, norm, down, up, inject, S: int, eps: float):
        of, dtype = (h[..., 0].numel(), S, h.shape[-1] // S, eps), down.dtype
        x = torch.empty(h.shape, dtype=dtype, device=h.device)
        _call("norm", of, dtype, h, norm, x)
        low = F.linear(x, down).float() / S
        mix = F.linear(F.silu(low).to(dtype), up)
        read = h.new_empty(*h.shape[:-1], of[2])
        _call("read", of, dtype, h, norm, mix, read)
        s = None if inject is None else torch.sigmoid(F.linear(x.to(inject.dtype), inject).float() / S)
        ctx.save_for_backward(h, norm, down, up, inject, low, mix, s)
        ctx.of = of
        return read, None if s is None else 2 * s

    @staticmethod
    def backward(ctx, g_read, g_back):
        h, norm, down, up, inject, low, mix, s = ctx.saved_tensors
        of, dtype, S = ctx.of, down.dtype, ctx.of[1]
        g_read = g_read.contiguous()
        g_mix = torch.empty_like(mix)
        _call("mix_back", of, dtype, h, norm, mix, g_read, g_mix)
        gate = torch.sigmoid(low)
        g_low = (g_mix @ up).float() * (gate + low * gate * (1 - gate)) / S
        g_x = [g_low.to(dtype) @ down, None if s is None else ((g_back * 2 * s * (1 - s) / S).to(inject.dtype) @ inject).to(dtype)]
        g_h = torch.empty_like(h)
        _call("back", of, dtype, h, norm, mix, g_read, *g_x, g_h)
        return g_h, None, None, None, None, None, None
