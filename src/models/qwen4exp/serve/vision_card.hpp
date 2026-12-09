// src/models/qwen4exp/serve/vision_card.hpp - which card the in-engine image encoder runs on, and where it borrows from.
//
// With a tier card (--peer-device) whose experts have a RAM copy, the encoder runs on that card and borrows the tier's
// last slots through PeerExperts::lend / give_back, as the prompt split does; otherwise (no tier card, --peer-exclusive,
// --exp vision_main=1) it runs on CUDA0 and borrows the expert cache's tail.  Plain arguments in, nothing held.
#pragma once

#include <cstdint>

namespace basalt::models::qwen4exp::serve {

/// The card of the encoder: `peer_device` (the first tier card, below 1: none) when it holds its experts' RAM copies
/// (`ram_copy`: --resident-experts, not `peer_exclusive`) and the run did not ask for CUDA0 (`main_card`); else 0.
inline int vision_card(int peer_device, bool ram_copy, bool peer_exclusive, bool main_card) {
    return peer_device >= 1 && ram_copy && !peer_exclusive && !main_card ? peer_device : 0;
}

/// The first slot of a tier cache of `slots` the encoder borrows to take `need` slots from the tail, when the experts
/// in slots below `floor` have no RAM copy to refill them (image_lend_floor); -1 when the tail left above `floor` is
/// smaller than `need`.
inline int64_t vision_loan_first(int64_t slots, int64_t need, int64_t floor) {
    return need > 0 && need <= slots - floor ? slots - need : -1;
}

}  // namespace basalt::models::qwen4exp::serve
