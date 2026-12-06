# include/basalt/models/qwen4exp

`options.hpp` declares Qwen4Exp native options, including the immutable projection artifact loaded once by the weight loader and the split-max pullback (`max_loop`, `max_loop_c`: `--max-loop c0,c1,c2,c3`, which needs `--loop-depth` 2 or 3 and the shared host KV pool).

`lora_file.hpp` is the engine's LoRA file format and host-only parser (`--lora NAME=FILE`). `kernels/lora.hpp` is the per-row adapter API (head and layer modules).
