# Native request serving

`session_engine.cpp` manages session admission, cache restore and decode rounds through the model adapter. Recheck backing after prompt respelling and extend it for a whole cached image before restoring. The bridge marks younger room probes with `BGEN backfill=1`; the runtime refuses them before binding a slot with a parked partial read, and they may only back KV from spare pages (no parking or preemption to make room).

The existing `STATS` subscription publishes `INFO kv_pool_free_cells=… kv_pool_total_cells=…` together at startup and on console ticks for models with a physical pool. No allocator sample is emitted on other models.

The measured-round chooser may still prefer joint windows. When it prefers serial windows with multiple ready slots, one turn is bounded by 96 committed tokens, then rotates to the next ready slot in slot order. Joint probes neither spend nor refill that budget; lone decode is uncapped.

`batch_round.cpp` feeds only retained output picks to the generation-local `loop_guard_policy.hpp` (not prompt rows or rejected proposals). An open full-mode event disables both next-window draft sources for its slot. A thinking cycle passes one sparse continuation penalty to that slot’s sampler; L4 emits an optional `BDONE` cause for the bridge’s existing close pass. Grammar slots are exempt. Thinking detection can tolerate a changing counter. Answer cycle confirmation requires digit-bearing tokens to agree across the qualifying suffix; the answer sentence detector keeps digits literal. Policy state is neither saved to conversation snapshots nor shared with a later admission.

A GEN-family command's `lora=<hex>` key gives the slot's LoRA adapters, one bit per `--lora` in order. The key is applied with `ucen=` in `set_cvec()`. A mask naming an adapter that is not loaded or not runnable is refused before restore. Phase A runs head adapters only: they leave the K/V as base, so prefix matching stays scoped by `ucen` alone.
