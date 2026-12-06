# src/models/qwen4exp

`adapter.cpp` and `flags.cpp` register the model and parse native options; load, prefill, decode and serve subdirectories own runtime work. `--max-loop c0,c1,c2,c3` (four finite numbers) turns on split max and needs `--loop-depth` 2 or 3; the start refuses it without the shared host KV pool.
