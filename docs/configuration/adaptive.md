# Adaptive expert tier

Flash-Next only. The GPUs hold part of the experts. The adaptive tier counts what the conversation routes to and, in rounds beside decode, moves the most
used experts into VRAM. The defaults are the fastest the project measured.

## How a round works

Routing counts rank the experts not in VRAM. A round swaps the most-routed ones in for the least-routed resident ones. A server round
takes three windows: copy out, copy in on a side stream, then use. Counts decay after each round. On the main card every layer ranks
together; on a peer card the main card takes its share first. Moving experts changes rounding, so a token's output depends on where the experts were when it ran. Rounds count windows and the window sizes follow the
drafts' outcomes, never the clock, so greedy output is the same run to run for the same session history (the same requests in the same order). A
different history, or a different `adapt-every`, places the experts differently and can change it. Requests running at the same time in several
slots still depend on when each arrives.

## Settings

| Setting | Default | Trade-off |
| --- | --- | --- |
| `adapt-every` | 1 on a server, 4 with `gpu-mode split` | Fewer, later rounds cost less link, but a topic change or a fresh engine waits N windows. |
| `adapt-swaps` | 96 | Bigger rounds catch up faster and move more bytes (about 2.6 MiB per NVFP4 expert each way). The RAM copy keeps four times N free places for the evicted experts; when the RAM has no room beside the experts, the copy gives back the coldest ones to keep them and warns when it cannot. |
| `peer-adapt-swaps` | `adapt-swaps` | Same, on the peer's link. `0` freezes the peer tier. |
| `adapt-decay` | 0.85 (0.7 with `gpu-mode split`) | Lower follows topic changes sooner. Higher keeps a long-run placement. |
| `expert-profile-save` | off | Saves the placement; a continuing workload starts on it, a different one starts wrong. |
| `light-expert-cpu` | 0 (off) | Below 1, the CPU computes more of the experts that are cheap for it and the GPUs hold more of the costly ones. |
| `cpu-node-share` | 0 (off) | On two NUMA nodes, each node holds a share of every RAM expert's rows and its threads compute them. |

## Light experts on the CPU (`light-expert-cpu F`)

A VRAM slot is worth an expert's demand times the CPU time it saves, per byte. The pack's formats differ by layer, so the CPU's cost per byte does
too. With `F` above 0, a layer is *light* when that cost is below the mean of the layers, and its experts' demand counts `F` times wherever the GPU
tiers choose between experts: the start's ranking (a profile holds only ranks, so demand is taken to fall as 1 / rank and a light expert at rank r
moves to r / F) and the routing counts of the adaptive rounds, on the main card and the peer. It is a soft prior: a very hot light expert stays on a
GPU and nothing is forced to the CPU. The rounds swap within a layer (on a pack whose blob sizes differ by layer), so how many slots each layer
holds is set at the start; in the rounds `F` only makes the light layers' swaps need more routing and go after the others'.

One token on 8 threads (Xeon E5-2683 v4, AVX2; `pool_native_test --bench`, Flash-Next's expert shape):

| gate/up over down | Blob MiB | CPU us per expert | us per MiB |
| --- | ---: | ---: | ---: |
| IQ4_XS over IQ4_NL | 2.54 | 79 | 31 (light) |
| IQ3_XXS over IQ4_NL | 2.08 | 115 | 56 (light) |
| IQ2_S over IQ4_NL | 1.88 | 117 | 62 (light) |
| IQ3_XXS over Q2_0 | 1.64 | 114 | 69 |
| IQ3_S over IQ4_NL | 2.22 | 177 | 80 |
| IQ2_S over Q2_0 | 1.44 | 116 | 81 |
| IQ3_S over Q2_0 | 1.78 | 180 | 101 |

So the key is the cost per byte and not a Q2_0 down: on this CPU a Q2_0 down costs what an IQ4_NL down does and takes less VRAM. The engine reads the
cost from the gate/up type (IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS; other types and packs with per-expert types are never light) and the bytes from the pack.
A pack of one format has no light layer. The start logs `light-expert CPU prior F: N of M layers eligible` with the experts of light and other
layers on CUDA0, on a peer alone and on the CPU. With `expert-profile-save`, the file holds the resident experts first and is weighed again on the
next start.

## Two NUMA nodes (`cpu-node-share F`)

On a machine with two sockets the RAM copy of the experts lies where the OS puts it, mostly on one node, and the pool's threads on the other node
read it over the socket link. With `F` above 0, the first `F` of the rows of each expert's gate, up and down matrices lie on node 0 and the rest on
node 1, and a pool thread takes the rows of the node it runs on first, then the other node's. Threads are not pinned. The answers are the same bytes.
Set `F` to node 0's part of the two nodes' combined read speed: 0.5 for equal nodes, 0.44 on the Xeon below (29 GB/s on node 0, 50 on node 1; the
best of 0.3 to 0.5 measured).

The pages are placed before the experts are read and before the copy is page-locked, on base pages (a node's rows are smaller than a 2 MiB page). The
start logs `the RAM copy's rows by NUMA node: A GiB on node 0, B GiB on node 1`. It stays off, with one line that says why, when the machine does not
have two nodes, a node has less room than its part and 4 GiB, the pack has per-expert types, or its blobs are not plain rows (NVFP4, EXL3). Both
cards then read the copy from both nodes: prompts and adaptive swaps cross the socket link for the part on the far node. Experts added by a RAM
top-up after the start lie where the OS puts them.

`hit=` in the `done` line counts only the main card's VRAM lookups, so a higher `hit` is not always faster. Compare `tg`.

## Cadence

A long cadence is what hurts: the first round of a fresh engine and every topic change wait for it. Small rounds can win where the card is small, since each round moves fewer experts over the link.
