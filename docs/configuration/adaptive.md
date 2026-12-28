# Adaptive expert tier

The adaptive tier applies to Qwen3.8-Flash-Next and Qwen4-35B-A3B when the GPUs hold only part of the experts. It counts
what the conversation routes to and, in rounds beside decode, moves the most
used experts into VRAM. The defaults are the fastest the project measured.

## How a round works

Routing counts rank the experts not in VRAM. A round swaps the most-routed ones in for the least-routed resident ones. A server round
takes three windows: copy out, copy in on a side stream, then use. Counts decay after each round. On the main card every layer ranks
together; on a peer card the main card takes its share first. Moving experts changes rounding, so a token's output depends on where the experts were when it ran. Rounds count windows and the window sizes follow the
drafts' outcomes, never the clock, so greedy replay depends on both the [starting expert placement](diagnostics.md#timing-and-profiles)
and the session history (the same requests in the same order). A
different history, or a different `adapt-every`, places the experts differently and can change it. Requests running at the same time in several
slots still depend on when each arrives.

On a single-slot Qwen4-35B-A3B server, a long prompt can borrow expert cache slots for its buffers. When the copies back to
VRAM overlap decode and adaptive routing counts are available, each window gives priority to the experts it just used
among the copies still waiting to start.
An expert can run on the CPU until its batch of copies lands. This makes the first windows' hit rate and rounding depend
on copy timing. `--reproducible` and `--adapt-swaps 0` make the prompt return the slots before decode.

[Frozen tier and reproducible mode](placement.md) compares the two flags that make runs repeatable, their limits and their cost.

## Settings

| Setting | Default | Trade-off |
| --- | --- | --- |
| `adapt-every` | 1 on a server, 4 with `gpu-mode split` | Fewer, later rounds cost less link, but a topic change or a fresh engine waits N windows. |
| `adapt-swaps` | 96 | Bigger rounds catch up faster and move more bytes (about 2.6 MiB per NVFP4 expert each way). The RAM copy keeps four times N free places for the evicted experts; when the RAM has no room beside the experts, the copy gives back the coldest ones to keep them and warns when it cannot. |
| `peer-adapt-swaps` | `adapt-swaps` | Same, on the peer's link. `0` freezes the peer tier. |
| `adapt-decay` | 0.85 (0.7 with `gpu-mode split`) | Lower follows topic changes sooner. Higher keeps a long-run placement. |
| `expert-profile-save` | off | Saves the placement; a continuing workload starts on it, a different one starts wrong. |
| `light-expert-cpu` | 0 (off) | Below 1, the CPU computes more of the experts that are cheap for it and the GPUs hold more of the costly ones. |
| `q2-experts` | off | Requests that allow it (`missed_q2`, `prompt_mode`) have missed experts computed from copies half the size: faster, and not the full model's exact answer. |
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
have two nodes, a node has less room than its part and 4 GiB, the pack has per-expert types, or its blobs are not plain rows (EXL3, STQ; NVFP4's 16 bytes of scales go with the last down rows). Both
cards then read the copy from both nodes: prompts and adaptive swaps cross the socket link for the part on the far node. Experts added by a RAM
top-up after the start lie where the OS puts them.

## 2-bit copies of missed experts (`q2-experts FILE`)

An expert on no card is computed by the CPU from the pack's weights. `q2-experts` names a second GGUF of the same model whose experts are all Q2_0;
`q2-cache-gib` (8) of them stand in RAM. A request says which of its decode rows may use them (`missed_q2`, also an alias's default): `off`, `drafts`
(the rows of drafted tokens, never the first row) or `all`. In such a row the ten experts are taken from the heaviest down; one may come from its copy
when the ones before it weigh more than `q2-score` (0.6) together, so the heaviest never does. It then does when no card holds it, its copy is there,
and every row of the window that needs it allows it; otherwise the pack's weights serve it. Tool grammars and experts with a LoRA slice always use the
pack's weights, and prompts unless their mode below says otherwise. `drafts` is not lossless either: an accepted draft's row is part of the conversation.

`prompt_mode` (a request's, or an alias's default) says the same for the prompt: `quality` (the default) or `performance`. In performance a new part
under 6,144 tokens (2,048 to 16,384 with one card, by its link) takes every expert that no card holds and that has a copy from it, however heavy: on
the CPU, and over the cards' links, which carry 40 % less for it. Longer parts are read as in quality. What is read so stays in the conversation: its
rows serve requests in performance only, while rows read in quality serve both. The first such prompt has the engine page-lock the copies in the
background (1/512 of their size in video memory on each card); until then the links bring the pack's weights and only the CPU uses copies. Decisions,
looped conversations and a model split over the cards by layers are read as in quality.

Copies come in the background and are never waited for: each window counts the missed experts that were light in every row (a count halves in 4,096
windows), every 64 windows up to 32 wanted ones replace the least wanted, and one a card took over leaves first. The counts are saved beside
`expert-profile-save` as `<file>.q2` and fill the copies at the next start. So the same prompt at temperature 0 may answer differently on another day;
`--exp q2_freeze=1` keeps the start's copies for a test. At the start a few copies are compared with every expert of their layer in the pack; if one is nearest to
another number, or a read fails later, the copies are off with a line in the log and the pack's weights serve every miss.

`q2-cache-gib` also changes while the engine runs (the Engine page, `SET q2-cache-gib N`; not on Windows): 0 to what every expert takes, 31.6 GiB for
Flash-Next, in steps of 64 copies. More keeps every copy; the new places come 64 at a time (84 MiB, page-locked too when a prompt has asked for that)
and fill with the usual rounds while replies run. Less keeps the most wanted copies, which move in RAM, and gives the rest of the RAM back at once, once
no prompt in performance mode is being read. A size is refused when it would leave the machine less than 8 GiB of available RAM (or `ram-reserve-mib`, if
that is more); a start takes only what fits by the same rule and says so in the log. `/metrics` `expert_copies` shows the places, the copies and what they
served ([running](../running.md)).

Which experts have a copy is decided by how often a reply that takes copies missed them, times the CPU time a copy saves for their format (an IQ3_XXS
expert saves about twice what an IQ4_XS one does). Replies that take no copies change nothing in that ranking.

While such a request runs alone, `q2-draft-cost` 1 keeps a draft while the chance that it is accepted pays for the time a row was measured to add, at the
tokens a millisecond of now, with times of their own for `drafts` and `all`; one window in 64 takes a draft more so that longer ones stay measured.
0 keeps the usual rule, which windows shared by several requests always use. `basalt q2` in the log says every 256 windows how much was light, how
much came from copies and how the drafts paid.

Flash-Next IQ4_XS on two RTX 5060 Ti and two Xeon E5-2683 v4, 24 GiB of copies (four kinds of reply and four at once, tokens a second added up; median
of three in turn): off 422, `drafts` 436, `all` 457 (450 with the usual drafting rule), quality mode `performance` 451. With 8 GiB about 38 % of the
misses found a copy instead of 56. On 4,935 forced tokens the mean KL divergence from the full model was 0.0013 for `drafts`, 0.0019 for `all` and
0.0070 for `performance`.

`hit=` in the `done` line counts only the main card's VRAM lookups, so a higher `hit` is not always faster. Compare `tg`.

## Cadence

A long cadence is what hurts: the first round of a fresh engine and every topic change wait for it. Small rounds can win where the card is small, since each round moves fewer experts over the link.
