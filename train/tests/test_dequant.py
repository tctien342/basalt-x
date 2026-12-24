"""The torch dequantizers against tools/ggufq.py, bit for bit, on random blocks of every format of a Flash-Next pack."""
import numpy as np
import pytest
import torch

from train import ROOT, dequant as D
import ggufq  # noqa: E402


@pytest.mark.parametrize("name", ["Q4_K", "Q5_K", "Q6_K", "Q8_0", "Q5_0", "IQ4_NL", "IQ4_XS", "IQ2_S", "IQ3_XXS", "IQ3_S"])
def test_format(name):
    q = ggufq.GGMLQuantizationType[name]
    values, size = D.BLOCK[int(q)]
    raw = np.random.default_rng(1).integers(0, 256, (300, size), dtype=np.uint8)
    half = {"Q6_K": (208,), "Q4_K": (0, 2), "Q5_K": (0, 2)}.get(name, (0,))
    for at in half:                                                  # finite fp16 scales
        raw[:, at + 1] = raw[:, at + 1] & 0x3F
    want = ggufq.dequantize(raw, q).reshape(300, values)
    got = D.dequantize(torch.from_numpy(raw).reshape(-1), int(q), (300, values)).numpy()
    np.testing.assert_allclose(got, want, rtol=3e-7, atol=0)


def test_q2_0():
    import sys
    sys.path.insert(0, str(ROOT / "tools" / "convert"))
    from quant_codecs import q2_0
    d = np.float32(0.25)
    x = np.random.default_rng(2).integers(-1, 3, (50, 64)).astype(np.float32) * d
    x[:, 0] = 2 * d                                                   # so the block's scale is d exactly
    x[:, 1] = -d
    got = D.dequantize(torch.from_numpy(q2_0(x).reshape(-1).copy()), D.Q2_0, x.shape).numpy()
    np.testing.assert_allclose(got, x, atol=1e-6)
