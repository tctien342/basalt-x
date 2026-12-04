# Native request serving

`session_engine.cpp` manages session admission, cache restore and decode rounds through the model adapter. Recheck backing after prompt respelling and extend it for a whole cached image before restoring.

`batch_round.cpp` feeds only retained output picks to the generation-local `loop_guard_policy.hpp` (not prompt rows or rejected proposals). An open full-mode event disables both next-window draft sources for its slot. A thinking cycle passes one sparse continuation penalty to that slot’s sampler; L4 emits an optional `BDONE` cause for the bridge’s existing close pass. Grammar slots are exempt. Policy state is neither saved to conversation snapshots nor shared with a later admission.
