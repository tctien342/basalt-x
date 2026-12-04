# Qwen4Exp CLI contracts

`options.cpp` validates model-specific settings. The serving verifier uses `kv_batch.hpp` to choose joint windows for unrotated INT8 or FP16 and solo turns for other formats. Selecting joint windows changes decode scheduling; it does not select the host backing policy.
