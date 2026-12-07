# include/basalt/model

`adapter.hpp` is the common C++ serving interface. Model sessions can opt in to one request-local projection; unsupported sessions keep the default no-op.

`segments.hpp` (header-only, no model code; `segment_twins` names the sequences of a pass that must compute identical rows, for the `--exp seg_check=1` self-check): `RowSegment`, the layout of several sequences read in one prompt pass - each sequence's rows, its own first position (it may resume from its state) and the two tokens before its first row (the PLE n-gram hash must not read the previous sequence's tokens) - with the pure helpers `segments_valid`, `segment_at`, `row_positions`, `ple_prev_at`, `ple_prev_after`. Tested in `tests/program/decision_batch_test.cpp`.
