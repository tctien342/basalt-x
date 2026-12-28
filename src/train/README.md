# src/train: the routed experts with a backward pass

`libbasalt_train.so` computes the routed MoE output of a layer and its vector-Jacobian product from a pack's quantised experts, for LoRA
training (`train/`, PyTorch). The experts are frozen: there is no gradient with respect to them. The engine neither links nor loads it.

- `experts.h`: the C ABI. `train/experts.py` is its ctypes wrapper, with the interface of `train/experts_torch.py`.
- `experts.cpp`: opens the pack, sorts a call's (token, pick) rows by expert, deals the experts to the cards and the CPU, adds the parts.
- `experts_ram.cpp`: `bt_ram` maps the engine's RAM copy of the experts read-only (`basalt/core/shared_experts.hpp`) and reads them there instead
  of the file, after every expert's checksum and, for one of each layer, the file's bytes were right. Each call looks first whether the copy is
  whole (else it reads the file) and fails when the engine gave it back meanwhile.
- `experts_cpu.cpp`: AVX2 (needs FMA, F16C and BMI2). Weights become FP32 a tile at a time; the decoders are the engine's
  (`src/kernels/cpu/iq_avx2_decode.inc`).
- `experts_card.cu`: a card. Groups of 8 experts become FP16 matrices in a scratch (the engine's `iq_kernels_quant.cuh`), then one cuBLAS
  product an expert and matrix. Resident experts stay quantised in VRAM; others are read from the file into pinned slots and streamed.

- `streams.h`, `streams.cu`: apart from the experts, a block's input read from the four residual streams, forward and backward
  (`train/streams.py`). One pass over a row does what takes PyTorch a dozen operators, each of which reads and writes 40 KB a token. The
  arithmetic is written once for the card and the host; on a card the work is queued on the caller's stream.

An expert is `down . (silu(gate . x) * (up . x))`. `bt_backward` computes the hidden rows again, so nothing is kept between the calls. Its
products: gate/up forward, `down^T g_y`, `[gate | up]^T` of the result; `g_w` needs no product of its own (`<down^T g_y, h>`).

Rows move between cards and the CPU as FP16 over their largest magnitude, which keeps gradients of any size in range. The split of the work
is a function of the call and of constants in `experts.cpp`, and sums are added in a fixed order: the same call gives the same bits.
While the caller computes between two calls the bus is idle, so a call that is told the next one's layer (`then`) ends by streaming up to 96
experts a card for it: those with the most rows at that layer's last call. In a backward pass that call was the forward pass of the same rows;
in a forward pass it is a guess from the last batch. The next call counts them as resident whether they have come yet or not, and leaves out
the ones it has no rows for. So a call's last bits then also depend on the call before it on the same layer.
The cards take the streamed experts in turns, whatever their speeds: a deal by measured rates gave every process other last bits, and those
tip some tokens' choice of experts, so two runs of one job had gradients 0.25 to 0.5 apart. The resident experts still count: with others
(`attach`'s `home`, chosen by the free card memory) the last bits differ.

Supported: packs with one gate/up type and one down type a layer (`experts.layout` v5 to v7), IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, IQ4_NL, Q5_0, Q2_0, and
NVFP4 for all three matrices. An NVFP4 expert ends in FP32 `{gate, up, down, 0}`: each matrix is its blocks times its factor, one multiplication after
the blocks' own values, which are exact in FP32 (`LayerFormat::scale`). A layer with NVFP4 beside another type is refused.

Build: `-DBASALT_TRAIN=ON`, target `basalt_train`, output `bin/libbasalt_train.so`. Test: `python -m unittest train.tests.test_experts` and `pytest train/tests/test_streams.py` in the
trainer's venv; `BASALT_TRAIN_CARDS=0,1` adds the cards (never beside a running engine).

Side effects: maps the pack read-only (its pages are page cache), starts CPU threads, and between `bt_attach` and `bt_release` holds device
memory (the experts, about 0.4 GiB a card and 0.2 GiB for the experts streamed ahead) and pinned host memory.
