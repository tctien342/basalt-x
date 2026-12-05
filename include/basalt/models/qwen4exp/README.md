# include/basalt/models/qwen4exp

`options.hpp` declares Qwen4Exp native options, including the immutable projection artifact loaded once by the weight loader.

`lora_file.hpp` is the engine's LoRA file format and host-only parser (`--lora NAME=FILE`). `kernels/lora.hpp` is the per-row adapter API (head and layer modules).
