// src/models/qwen4exp/serve/prompt_read.hpp - one prompt part's read: the prompt path's buffers lent from the expert cache (or
// the stages' tiers), the read on the main card or across the cards, and the buffers given back.
#pragma once

#include "engine.hpp"

namespace basalt::models::qwen4exp::serve {

/// `--exp loop_p1=1`: the device scratch (`bytes` on card `dev`) a looped read snapshots the core's pre-chunk state in and runs the loop ops on
/// (the prompt path's layouts carve no loop scratch then, so only a looped read ever pays for it).  Made by the
/// first call and kept for the next reads (grown or moved when a later call asks for more or another card); null with `e` set when
/// the allocation fails.  `loop_p1_release` gives it back (no read may be running).
void* loop_p1_scratch(int dev, size_t bytes, std::string& e);
void loop_p1_release();

class PromptRead {
public:
    using PfPart = Engine::PfPart;
    /// `ids`: the prompt's tokens indexed by position (valid from the part's first), `view`: the session state the part is
    /// read into, `last`: the position of the prompt's last token (the one its first window feeds), `slot`: the slot the part
    /// belongs to (its draft K/V store), `loop_slot`: the slot whose looped state the part is read into (Looped-Qwen4:
    /// `slot_looped`), else -1.
    PromptRead(Engine& rt, basalt::core::SessionState* view, const int64_t* ids, int64_t last, int slot = -1,
            int loop_slot = -1)
        : rt_(rt), view(view), ids(ids), last(last), slot_(slot), loop_slot_(loop_slot) {}

    /// Positions [a0, b0) read into the session (across the cards when the part is long enough and they are idle).
    bool read(int64_t a0, int64_t b0, const std::function<void(int64_t)>& progress, std::string& e);
    /// The rows of several sequences (the sessions the prompt paths hold segments for: Prefill::set_segments) in one run on the
    /// main card's chain, `tokens` laid out one sequence after the other, the first at `pos0`, none past `end`: no split
    /// across cards.  The caller has set the segments and clears them.
    /// `on_rows`: the last stage's chunk hook (the final rows of the pass: the decisions' head, the chats' drafter rows); none: no rows are kept.
    bool read_many(const int64_t* tokens, int64_t total, int64_t pos0, int64_t end, std::string& e,
                   const decltype(basalt::prefill::Prefill::on_chunk)& on_rows = nullptr);
    /// Return the prompt's loan and, with `release_own`, its own buffers (a read paused between chunks keeps them).
    bool finish(const std::vector<uint32_t>& hist, std::string& e, bool release_own = true);

    struct SplitPlan { int64_t chunk = 0, head = 0; int stages = 0; std::vector<int> cuts; };

    friend class Engine;

private:
    bool refill_issue(PfPart& p, std::string& e, bool assign = true);
    bool refill_wait(PfPart& p, std::string& e);
    bool refill_one(PfPart& p, std::string& e);
    void free_own(PfPart& p);
    bool refill(std::string& e);
    bool read_part(int64_t a0, int64_t b0, std::string& e);
    bool lend(int64_t tokens, std::string& e, int64_t chunk = 0, int64_t head = 0, int64_t end = 0);   ///< end: the read's last position + 1
    /// The longest chunk a read of the main card alone brings only the routed experts for, the second card and both links beside
    /// it (--prefill-link-cost); 0: none (no such card, or it is lent; a layer split; a loop; a read beside the windows).
    int64_t routed_chunk_max() const;
    SplitPlan split_plan(int64_t a0, int64_t b0, const char* no_split);
    bool read_split(int64_t a0, int64_t b0, const SplitPlan& plan, bool& ran, std::string& e);
    int64_t loop_chunk(int64_t tokens) const;
    bool read_looped(int64_t a0, int64_t b0, int64_t chunk, std::string& e);
    void make_loop_view(basalt::core::SessionState& v, size_t stage, int pass) const;

    Engine& rt_;
    basalt::core::SessionState* view;
    const int64_t* ids;
    int64_t last;
    int slot_;
    int loop_slot_;
    std::function<void(int64_t)> progress_;
    bool ov_copied = false;
    bool beside_ = false;
    int64_t resumed_chunk = 0;
};

}  // namespace basalt::models::qwen4exp::serve
