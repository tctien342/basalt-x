# Qwen4Exp serving runtime

`qfn_serve.cpp` connects the model to the common serving loop; `verify.cpp` binds per-stage slot sessions and decides whether a decode window can combine rows from several slots. FP16 and INT8 can share a window even with independent streamed host backing. Other KV formats use solo turns. Shared host FP16 mode with peer experts refuses incomplete VRAM coverage and reserves independent prefill scratch. Pool diagnostics use the allocator's actual capacity. This layer captures CUDA graphs and reads the effective engine KV options.
