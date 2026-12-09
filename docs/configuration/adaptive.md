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
| `tier-policy` | `hot` | `cost` ranks by routing counts weighted per layer ([below](#tier-policy)). An experiment switch. |
| `adapt-decay` | 0.85 (0.7 with `gpu-mode split`) | Lower follows topic changes sooner. Higher keeps a long-run placement. |
| `expert-profile-save` | off | Saves the placement; a continuing workload starts on it, a different one starts wrong. |

`hit=` in the `done` line counts only the main card's VRAM lookups, so a higher `hit` is not always faster. Compare `tg`.

## `tier-policy`

Flash-Next / Qwen4 with batch windows. `hot` (the default) ranks experts for the swap rounds by their decayed routing counts, which minimises the CPU *entries*. The CPU pool's cost is not per entry: a layer with any CPU job pays a fixed ~75 us and about 50 us per further expert (P4 `pool_numa_bench`: 1 expert 123 us, 2: 159, 5: 328), while one more expert on CUDA0 costs ~6 us, so an expert that removes the last CPU job of a layer is worth more than one in a layer that keeps several. `cost` multiplies the counts of layer l by `w_l = 1 + 1.5 * (1 - p_l)`, where `p_l` is the share of recent windows in which the layer had a CPU job (an EMA the dispatcher keeps; a layer without a measurement has `w = 1`). A layer that always has CPU jobs keeps `w = 1` (the `hot` ranking); a nearly CPU-free layer counts up to 2.5 times and attracts slots until it is CPU-free. The weights apply to the ranking only (main and peer rounds, the once-routed swaps and the peer-copy check); the decay, the saved profile and the thresholds (1.5 gain, 2.0 candidate floor, promotion margin) are unchanged, but they now read weighted counts. The engine logs `tier policy: cost (alpha 1.50)` at start. It is an experiment switch: placement changes rounding like any other swap, and no gain is claimed until measured.

## Cadence

A long cadence is what hurts: the first round of a fresh engine and every topic change wait for it. Small rounds can win where the card is small, since each round moves fewer experts over the link. [basalt-probe](../probe.md) tries these values on your machine, small rounds included.
