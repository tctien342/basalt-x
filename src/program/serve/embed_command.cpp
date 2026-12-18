// src/program/serve/embed_command.cpp - the EMB command: prefill-only embeddings through ModelSession::embed (embed_line.hpp has the wire form).
//
//   EMB [layer=<L|final>] [pool=last|mean] <ids> ; <ids> ...
//   -> EMB OK <n_texts> <dim> <layer> <pool> <rows> <ms> <pack tag>   then   EV <i> <base64 little-endian float32 x dim>   per text
//   -> ERR EMB: <why>   (one line; nothing computed)
// One short pass between two decode windows (the engine thread runs it like a decision pass); no slot, no KV, no conversation entry is touched.
#include "embed_line.hpp"
#include "embed_stop.hpp"
#include "state.hpp"

#include "basalt/log.hpp"

#include <chrono>
#include <cstdio>

namespace basalt::program::serve {

void Runtime::embed_command(const std::string& line) {
    const EmbedStopScope stale_stop(stop_req);   // a STOP from before this line is not this command's (embed_stop.hpp)
    const auto fail = [](const std::string& why) {
        std::printf("ERR EMB: %s\n", why.c_str());
        std::fflush(stdout);
    };
    basalt::model::ModelSession& ses = slot_session(0);
    basalt::model::ModelSession::EmbedInfo info;
    if (!ses.embed_info(info)) return fail("off (the engine runs without --embed-batch)");
    EmbedLine el;
    std::string why;
    if (!parse_embed_line(line, el, why)) return fail(why);
    if (el.layer > info.layers) return fail("layer " + std::to_string(el.layer) + " is past the model's " + std::to_string(info.layers));
    const bool chat = batch_on();
    std::vector<float> vec;
    const auto t0 = std::chrono::steady_clock::now();
    const basalt::model::Result res = ses.embed(el.texts, el.layer, el.mean, [&] { return halted(); }, vec);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (!res.ok()) return fail(res.message);
    if (vec.size() != el.texts.size() * (size_t) info.dim) return fail("the model returned the wrong number of values");
    int64_t rows = 0;
    for (const auto& t : el.texts) rows += (int64_t) t.size();
    std::printf("EMB OK %zu %d %d %s %lld %.1f %s\n", el.texts.size(), info.dim, el.layer == 0 ? info.layers : el.layer, el.mean ? "mean" : "last",
                (long long) rows, ms, info.tag.c_str());
    for (size_t i = 0; i < el.texts.size(); ++i)
        std::printf("EV %zu %s\n", i, base64_f32(vec.data() + i * (size_t) info.dim, (size_t) info.dim).c_str());
    std::fflush(stdout);
    basalt::log::info("basalt serve", "EMB: %zu texts, %lld rows, %.1f ms%s", el.texts.size(), (long long) rows, ms, chat ? "; chat active" : "");
}

}  // namespace basalt::program::serve
