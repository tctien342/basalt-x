"""libbasalt_train.so against numpy: a small pack of random blocks in every format, and the calls in double precision.

The CPU by default. BASALT_TRAIN_CARDS="0,1" adds the cards (never beside a running engine)."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for p in (str(ROOT / "tools"), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)
import ggufq                                                                        # noqa: E402
from model_file import ModelFile, ModelWriter                                                  # noqa: E402
from train.dequant import dequantize                                                # noqa: E402
from train.experts import LIBRARY, Experts                                          # noqa: E402

N, FF, EXPERTS, K = 512, 128, 24, 4
IQ3_XXS, IQ4_NL, IQ3_S, IQ2_S, IQ4_XS, Q2_0, Q5_0, NVFP4 = 18, 20, 21, 22, 23, 42, 6, 40
BLOCK = {IQ3_XXS: (256, 98), IQ3_S: (256, 110), IQ2_S: (256, 82), IQ4_XS: (256, 136), IQ4_NL: (32, 18), Q2_0: (64, 18), Q5_0: (32, 22), NVFP4: (64, 36)}
LAYERS = [(IQ2_S, Q2_0), (IQ2_S, IQ4_NL), (IQ3_XXS, Q2_0), (IQ3_XXS, IQ4_NL), (IQ3_S, Q2_0), (IQ3_S, IQ4_NL), (IQ4_XS, IQ4_NL),
          (IQ3_XXS, Q5_0), (IQ4_XS, Q5_0), (NVFP4, NVFP4)]
CARDS = [int(c) for c in os.environ.get("BASALT_TRAIN_CARDS", "").split(",") if c]


def random_rows(rng, qtype: int, rows: int, cols: int) -> np.ndarray:
    per, size = BLOCK[qtype]
    b = rng.integers(0, 256, (rows, cols // per, size), dtype=np.uint8)
    if qtype == NVFP4:
        return b.reshape(rows, -1)
    scale = {IQ3_S: 2e-4, IQ4_XS: 2e-5, IQ4_NL: 4e-4, Q2_0: 3e-2}.get(qtype, 8e-4)   # weights of a few hundredths
    b[..., :2] = (rng.uniform(0.5, 1.5, (rows, cols // per)) * scale).astype("<f2")[..., None].view(np.uint8)
    return b.reshape(rows, -1)


def dequantized(qtype: int, blocks: np.ndarray, cols: int, factor=np.float32(1)) -> np.ndarray:
    if qtype == NVFP4:                                                               # test_dequant.py holds it to the format's description
        return (dequantize(torch.from_numpy(blocks).reshape(-1), NVFP4, (blocks.size // 36 * 64 // cols, cols)).numpy() * factor).astype(np.float64)
    if qtype != Q2_0:
        return ggufq.dequantize(blocks, ggufq.GGMLQuantizationType(qtype)).reshape(-1, cols).astype(np.float64)
    b = blocks.reshape(-1, 18)
    codes = (b[:, 2:, None] >> np.array([0, 2, 4, 6], np.uint8)) & 3
    return ((codes.reshape(-1, 64).astype(np.float64) - 1) * b[:, :2].copy().view("<f2")).reshape(-1, cols)


def write_pack(path: str, rng) -> list:
    """Writes the pack; returns weights[layer][expert] = (gate/up, down) in double precision."""
    blobs, lines, weights, off = [], [], [], 0
    for layer, (gu, dn) in enumerate(LAYERS):
        rows, size = [], 0
        for _ in range(EXPERTS):
            a, b = random_rows(rng, gu, 2 * FF, N), random_rows(rng, dn, N, FF)
            f = (rng.uniform(1, 3, 4) * 1e-5).astype("<f4") if gu == NVFP4 else np.empty(0, "<f4")       # the factors of gate, up, down
            gate_up = [dequantized(gu, m, N, *f[i:i + 1]) for i, m in enumerate(np.split(a, 2))]
            rows.append((np.concatenate(gate_up), dequantized(dn, b, FF, *f[2:3])))
            blobs += [a.tobytes(), b.tobytes(), f.tobytes()]
            size = a.size + b.size + f.nbytes
        lines.append(f"{layer} {gu} {dn} {off} {size}")
        weights.append(rows)
        off += EXPERTS * size
    w = ModelWriter(path)
    w.add_bytes("experts", b"".join(blobs))
    w.add_bytes("experts.layout", ("# experts v5: layer gu_type d_type offset blob_bytes\n" + "\n".join(lines) + "\n").encode())
    kv = {"general.architecture": "toy", "toy.expert_count": EXPERTS, "toy.embedding_length": N, "toy.expert_feed_forward_length": FF}
    w.add_bytes("meta", json.dumps({"format": "basalt", "version": 3, "gguf_kv": kv, "tensors": {}}).encode())
    w.close()
    return weights


def silu(g):
    return g / (1 + np.exp(-g))


def reference(weights, ids, w, x, g_y=None):
    """y, or (g_x, g_w): an expert at a time, in double precision."""
    y, g_x, g_w = np.zeros(x.shape), np.zeros(x.shape), np.zeros(w.shape)
    for e in np.unique(ids):
        t, j = np.nonzero(ids == e)                            # a token has an expert once
        gu, down = weights[e]
        g, u = np.split(x[t] @ gu.T, 2, axis=1)
        h, a = silu(g) * u, w[t, j][:, None]
        y[t] += a * (h @ down.T)
        if g_y is not None:
            v, s = g_y[t] @ down, 1 / (1 + np.exp(-g))
            g_w[t, j] = (v * h).sum(1)
            g_x[t] += a * (np.concatenate((v * s * (1 + g * (1 - s)) * u, v * g * s), 1) @ gu)
    return y if g_y is None else (g_x, g_w)


def error(got, want) -> float:
    return float(np.linalg.norm(np.asarray(got, np.float64) - want) / np.linalg.norm(want))


@unittest.skipUnless(LIBRARY.exists(), f"{LIBRARY} is not built (-DBASALT_TRAIN=ON)")
class ExpertsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.path = str(Path(cls.dir.name) / "toy.basalt")
        cls.weights = write_pack(cls.path, np.random.default_rng(1))

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()

    def call(self, T, seed=2):
        rng = np.random.default_rng(seed)
        p = np.arange(1, EXPERTS + 1) ** -1.0                  # a few experts get most rows, some a single one
        ids = np.stack([rng.choice(EXPERTS, K, replace=False, p=p / p.sum()) for _ in range(T)])
        w = rng.dirichlet(np.ones(K), T).astype(np.float32)
        x, g = rng.standard_normal((2, T, N)).astype(np.float32)
        x *= rng.uniform(0.1, 10, (T, 1)).astype(np.float32)
        g *= 1e-9                                              # a loss gradient is far below FP16's range
        return ids, w, x, g

    def compare(self, e, T, tolerance, device="cpu"):
        ids, w, x, g = self.call(T)
        ti, tw, tx, tg = (torch.from_numpy(a).to(device) for a in (ids, w, x, g))
        for layer, kinds in enumerate(LAYERS):
            with self.subTest(types=kinds, tokens=T, device=device):
                y = e.forward(layer, [ti], [tw], [tx])[0].cpu()
                g_x, g_w = (a[0].cpu() for a in e.backward(layer, [ti], [tw], [tx], [tg]))
                r_x, r_w = reference(self.weights[layer], ids, w, x, g)
                self.assertLess(error(y, reference(self.weights[layer], ids, w, x)), tolerance)
                self.assertLess(error(g_x, r_x), tolerance)
                self.assertLess(error(g_w, r_w), tolerance)

    def test_weights_are_the_reference_dequantisers(self):
        e = Experts(self.path, threads=2)
        for layer, experts in enumerate(self.weights):
            for expert in (0, EXPERTS - 1):
                for got, want in zip(e.weights(layer, expert), experts[expert]):
                    np.testing.assert_allclose(got, want, rtol=0 if LAYERS[layer][0] == NVFP4 else 3e-7, atol=0)

    def test_nvfp4_beside_another_type_or_without_its_factors_is_refused(self):
        size = 3 * N * FF // 64 * 36
        for line, why in ((f"0 {NVFP4} {Q2_0} 0 {size}", "types 40 / 42 are not supported"), (f"0 {Q2_0} {NVFP4} 0 {size}", "types 42 / 40 are not supported"),
                          (f"0 {NVFP4} {NVFP4} 0 {size}", "size does not match")):
            path = str(Path(self.dir.name) / "bad.basalt")
            w = ModelWriter(path)
            w.add_bytes("experts", bytes(EXPERTS * size))
            w.add_bytes("experts.layout", f"# experts v6: x\n{line}\n".encode())
            kv = {"general.architecture": "toy", "toy.expert_count": EXPERTS, "toy.embedding_length": N, "toy.expert_feed_forward_length": FF}
            w.add_bytes("meta", json.dumps({"format": "basalt", "version": 3, "gguf_kv": kv, "tensors": {}}).encode())
            w.close()
            with self.subTest(line), self.assertRaisesRegex(RuntimeError, why):
                Experts(path, threads=1)

    def test_reference_gradients_are_the_finite_differences(self):
        ids, w, x, g = self.call(3)
        w, x, g = w.astype(np.float64), x.astype(np.float64), g.astype(np.float64) * 1e9
        rng = np.random.default_rng(5)
        for weights in self.weights:
            g_x, g_w = reference(weights, ids, w, x, g)
            dx, dw, h = rng.standard_normal(x.shape), rng.standard_normal(w.shape), 1e-5
            loss = lambda s: float((g * reference(weights, ids, w + s * dw, x + s * dx)).sum())    # noqa: E731
            want = (loss(h) - loss(-h)) / (2 * h)
            self.assertAlmostEqual(float((g_x * dx).sum() + (g_w * dw).sum()) / want, 1, delta=1e-6)

    def test_cpu(self):
        e = Experts(self.path, threads=4, max_tokens=400, max_k=K)
        for T in (1, 7, 400):
            self.compare(e, T, 2e-6)

    def test_the_bits_do_not_depend_on_the_threads(self):
        ids, w, x, g = (torch.from_numpy(a) for a in self.call(300))
        out = []
        for threads in (1, 5):
            e = Experts(self.path, threads=threads)
            out.append((e.forward(3, [ids], [w], [x])[0], *(a[0] for a in e.backward(3, [ids], [w], [x], [g]))))
        for a, b in zip(*out):
            self.assertTrue(torch.equal(a, b))

    def test_dtype_and_zero_weight(self):
        e = Experts(self.path, threads=2)
        ids, w, x, g = (torch.from_numpy(a) for a in self.call(9))
        w[:, 1] = 0
        y, = e.forward(0, [ids], [w], [x.bfloat16()])
        self.assertEqual(y.dtype, torch.bfloat16)
        (g_x,), (g_w,) = e.backward(0, [ids], [w], [x], [g])
        r_x, r_w = reference(self.weights[0], ids.numpy(), w.numpy(), x.numpy(), g.numpy())
        self.assertLess(error(g_w, r_w), 2e-6)                 # the pick's own gradient does not vanish with its weight
        self.assertLess(error(g_x, r_x), 2e-6)

    def norms(self, e, T, tolerance, device="cpu"):
        ids, w, x, _ = self.call(T)
        ti, tw, tx = (torch.from_numpy(a).to(device) for a in (ids, w, x))
        for layer in (0, len(LAYERS) - 1):
            (y,), (size,) = e.norms(layer, [ti], [tw], [tx])
            self.assertEqual((y.device, size.device), (tx.device, tx.device))
            self.assertLess(error(y.cpu(), reference(self.weights[layer], ids, w, x)), tolerance)
            alone = [np.linalg.norm(reference(self.weights[layer], ids[:, [j]], np.ones((T, 1)), x), axis=1) for j in range(K)]
            self.assertLess(error(size.cpu(), np.stack(alone, 1)), tolerance)

    def test_norms(self):
        for most in (400, 37):                                 # in one call, and in pieces
            self.norms(Experts(self.path, threads=4, max_tokens=most, max_k=K), 90, 2e-6)

    def test_errors(self):
        with self.assertRaises(RuntimeError):
            Experts(self.path + ".missing")
        e = Experts(self.path, threads=1, max_tokens=8, max_k=K)
        ids, w, x, _ = (torch.from_numpy(a) for a in self.call(9))
        with self.assertRaisesRegex(RuntimeError, "limits"):
            e.forward(0, [ids], [w], [x])
        ids[0, 0] = EXPERTS
        with self.assertRaisesRegex(RuntimeError, "out of range"):
            e.forward(0, [ids[:8]], [w[:8]], [x[:8]])

    def ram_copy(self, change=lambda at, copy, head: None) -> int:
        """What the engine shares: every expert at another place than in the file, the table (core/shared_experts.hpp) behind them."""
        def total(b: bytes) -> int:
            mask, odd = 2**64 - 1, 0x9E3779B97F4A7C15
            def mix(at, word):
                v = (at ^ word) * odd & mask
                return (v << 29 | v >> 35) & mask
            h, words = [len(b), 1, 2, 3], np.frombuffer(b[:len(b) // 32 * 32], "<u8").tolist()
            for i, word in enumerate(words):
                h[i % 4] = mix(h[i % 4], word)
            for byte in b[len(b) // 32 * 32:]:
                h[0] = mix(h[0], byte)
            for one in h[1:]:
                h[0] = mix(h[0], one)
            return h[0]
        file, off, _ = ModelFile(self.path).at("experts")
        raw, st, places, copy, at = Path(file).read_bytes()[off:], os.stat(file), [], bytearray(b"\xff" * 4096), 0
        for layer in Experts(self.path, threads=1).layers:
            for _ in range(EXPERTS):
                blob, at = raw[at:at + layer[2]], at + layer[2]
                places.append([len(copy), len(blob), total(blob)])
                copy += blob + b"\xee" * 64
        copy += bytes(-len(copy) % 4096)
        head = [0x3130545850585342, len(LAYERS), EXPERTS, len(copy), st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, 1]
        change(places, copy, head)
        table = np.array(head + sum(places, []), "<u8").tobytes()
        fd = os.memfd_create("copy")
        self.addCleanup(os.close, fd)
        os.write(fd, bytes(copy) + table + bytes(-len(table) % 4096))
        return fd

    def test_the_engines_ram_copy(self):
        fd = self.ram_copy()
        ids, w, x, g = (torch.from_numpy(a) for a in self.call(300))
        def outputs(e):
            return [t for layer in range(len(LAYERS)) for t in (e.forward(layer, [ids], [w], [x])[0], *(a[0] for a in e.backward(layer, [ids], [w], [x], [g])))]
        e = Experts(self.path, threads=4)
        want = outputs(e)
        self.assertTrue(e.from_ram(f"/proc/{os.getpid()}/fd/{fd}"))
        for a, b in zip(outputs(e), want):
            self.assertTrue(torch.equal(a, b))
        # the engine takes it away: even, its pages are gone, and the file is read; filled again: odd, and it is read again
        size = os.fstat(fd).st_size
        tail = (72 + 24 * len(LAYERS) * EXPERTS + 4095) // 4096 * 4096
        held = os.pread(fd, size - tail, 0)
        os.pwrite(fd, (2).to_bytes(8, "little"), size - tail + 64)
        os.pwrite(fd, bytes(size - tail), 0)
        for a, b in zip(outputs(e), want):
            self.assertTrue(torch.equal(a, b))
        os.pwrite(fd, held, 0)
        os.pwrite(fd, (3).to_bytes(8, "little"), size - tail + 64)
        for a, b in zip(outputs(e), want):
            self.assertTrue(torch.equal(a, b))
        os.pwrite(fd, bytes(size - tail), 0)                   # proof that it is the copy that is read
        self.assertFalse(torch.equal(e.forward(0, [ids], [w], [x])[0], want[0]))

    def test_a_ram_copy_that_is_not_right_is_not_read(self):
        def byte(at, copy, head):
            copy[at[EXPERTS + 1][0] + 5] ^= 1
        def other_expert(at, copy, head):                      # right checksums, two experts of layer 0 under each other's number
            at[1], at[2] = at[2], at[1]
        def head_word(i, value):
            return lambda at, copy, head: head.__setitem__(i, value)
        def outside(at, copy, head):
            at[3][0] = len(copy) - 8
        want = {"checksum": byte, "not the file's": other_expert, "another file": head_word(5, 1), "not of this model": head_word(0, 7),
                "wrong checksum": outside}
        for why, change in want.items():
            with self.subTest(why):
                e = Experts(self.path, threads=2)
                with self.assertRaisesRegex(RuntimeError, why):
                    e._check(e.lib.bt_ram(e.handle, f"/proc/self/fd/{self.ram_copy(change)}".encode()))
                self.compare(e, 7, 2e-6)
        self.assertFalse(e.from_ram(None))
        self.assertFalse(e.from_ram("/proc/self/fd/999"))

    def test_placement(self):
        e = Experts(self.path, threads=1)
        order = np.array([(layer, x) for x in range(EXPERTS) for layer in range(e.n_layers)])
        whole = sum(layer[2] for layer in e.layers)            # one expert of every layer
        budgets = [whole, whole // 2]
        home = e.place(budgets, order)
        for card, budget in enumerate(budgets):
            used = sum(e.layers[layer][2] * int((home[layer] == card).sum()) for layer in range(e.n_layers))
            self.assertTrue(0 < used <= budget)
        self.assertTrue((home[:, 0] >= 0).all())               # the most used pairs come first

    @unittest.skipUnless(CARDS, "BASALT_TRAIN_CARDS is not set")
    def test_cards(self):
        T = 5000                                               # an expert with more rows than a batch holds
        e = Experts(self.path, threads=4, max_tokens=T, max_k=K)
        rng = np.random.default_rng(3)
        for home in (rng.integers(-1, len(CARDS), (len(LAYERS), EXPERTS)), np.full((len(LAYERS), EXPERTS), -1)):
            e.attach(CARDS, home)
            for device in ["cpu"] + [f"cuda:{c}" for c in CARDS]:
                self.compare(e, 60, 2e-3, device)
                self.norms(e, 60, 2e-3, device)
            self.compare(e, T, 2e-3, f"cuda:{CARDS[0]}")
            ids, w, x, g = (torch.from_numpy(a).to(f"cuda:{CARDS[0]}") for a in self.call(700))
            first, again = ((e.forward(1, [ids], [w], [x]), *e.backward(1, [ids], [w], [x], [g])) for _ in range(2))
            for (a,), (b,) in zip(first, again):
                self.assertTrue(torch.equal(a, b))
        e.release()
        self.compare(e, 7, 2e-6)

    @unittest.skipUnless(CARDS, "BASALT_TRAIN_CARDS is not set")
    def test_experts_streamed_ahead(self):
        e = Experts(self.path, threads=4, max_tokens=900, max_k=K)
        dev = f"cuda:{CARDS[0]}"
        def turn(T, seed):                                     # two layers forward and back, each call told the next one's layer
            ids, w, x, g = self.call(T, seed)
            i, j, a, b = ([torch.from_numpy(v).to(dev)] for v in (ids, w, x, g))
            got = [e.forward(1, i, j, a, 2)[0], e.forward(2, i, j, a, 2)[0], *(v[0] for v in e.backward(2, i, j, a, b, 1)), *(v[0] for v in e.backward(1, i, j, a, b, 1))]
            one, two = self.weights[1], self.weights[2]
            want = [reference(one, ids, w, x), reference(two, ids, w, x), *reference(two, ids, w, x, g), *reference(one, ids, w, x, g)]
            for v, r in zip(got, want):
                self.assertLess(error(v.cpu(), r), 2e-3)
            return got
        for home in (np.random.default_rng(3).integers(-1, len(CARDS), (len(LAYERS), EXPERTS)), np.full((len(LAYERS), EXPERTS), -1)):
            e.attach(CARDS, home)
            turn(700, 2)
            first, _, again = turn(700, 2), turn(3, 5), turn(700, 2)       # a few rows after many: most of what is ahead is not wanted
            for a, b in zip(first, turn(700, 2)):                          # the call before was the same too
                self.assertTrue(torch.equal(a, b))
            for a, b in zip(first[2:], again[2:]):                         # and a backward pass follows its own forward pass
                self.assertTrue(torch.equal(a, b))
            streamed = [c["stream_bytes"] for c in e.stats()["cards"]]
            self.assertGreater(sum(streamed), 0)
            e.forward(1, *([torch.from_numpy(v).to(dev)] for v in self.call(700)[:3]), 5)   # told one layer, called with another
            self.compare(e, 60, 2e-3, dev)
            e.release()                                                    # with experts on their way


if __name__ == "__main__":
    unittest.main()
