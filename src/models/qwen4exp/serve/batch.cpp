// src/models/qwen4exp/serve/batch.cpp - batch operations for the persistent engine.
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "basalt/protocol.hpp"
#include "qfn_state.hpp"
#include "../../../program/serve/logprobs.hpp"

namespace basalt::models::qwen4exp::serve {

namespace {
// stable insertion sort for the few slots a window holds
template <class Less>
void sort_small(int* v, int n, Less less) {
    for (int i = 1; i < n; ++i) {
        const int x = v[i];
        int j = i;
        for (; j > 0 && less(x, v[j - 1]); --j) v[j] = v[j - 1];
        v[j] = x;
    }
}
}  // namespace

uint64_t QfnRuntime::row_hash(int t) {
    lh_buf.resize((size_t) n_vocab);
    if (!ver.copy_logits(t, lh_buf.data())) return 0;
    uint64_t h = 1469598103934665603ull;
    const uint32_t* w = reinterpret_cast<const uint32_t*>(lh_buf.data());
    for (size_t i = 0; i < lh_buf.size(); ++i) { h ^= w[i]; h *= 1099511628211ull; }
    return h;
}

// Isolated synthetic diagnostics only. Never a sampling input.
bool QfnRuntime::trace_first_row(int slot, int64_t pos, int rows) const {
    static const double first = basalt::core::exp_flag("shared_first_row_trace_pos", -1);
    static const double selected = basalt::core::exp_flag("shared_first_row_trace_slot", -1);
    const bool selected_slot = selected < 0 ? slot > 0 : slot >= 0 && slot == selected;
    return first >= 0 && selected_slot && rows == 1 && !mtp_on && shared_pages &&
           pos >= first && pos - first < 16;
}

void QfnRuntime::trace_first_row_state(const char* route, int slot, int64_t pos,
                                       const basalt::core::SessionState& state) {
    uint64_t digest[10] = {};
    const bool ok = session_digest(state, pos, digest);
    std::string parts;
    for (uint64_t word : digest) {
        char buf[19];
        std::snprintf(buf, sizeof buf, " %016llx", (unsigned long long) word);
        parts += buf;
    }
    uint64_t ple = 1469598103934665603ull;
    for (int i = 0; i < 2; ++i) ple = (ple ^ (uint32_t) state.ple_prev[i]) * 1099511628211ull;
    basalt::log::raw("BOUNDARY pre %s %d %lld covered=%d ple=%016llx%s\n", route, slot, (long long) pos,
                     (int) ok, (unsigned long long) ple, parts.c_str());
}

void QfnRuntime::trace_first_row_residual(const char* route, int slot, int64_t pos) {
    const basalt::core::OnDevice on_device(0);
    const size_t n = size_t(g.hc) * size_t(g.n_embd);
    std::vector<uint32_t> bits(n);
    const bool ok = cudaMemcpy(bits.data(), ver.final_R(0), n * sizeof(uint32_t),
                               cudaMemcpyDeviceToHost) == cudaSuccess;
    uint64_t h = 1469598103934665603ull;
    if (ok) for (auto word : bits) h = (h ^ word) * 1099511628211ull;
    basalt::log::raw("BOUNDARY post %s %d %lld residual=%016llx words=%zu\n", route, slot, (long long) pos,
                     (unsigned long long) (ok ? h : 0), n);
    std::vector<uint64_t> hashes;
    if (!ver.copy_row_boundaries(hashes)) return;
    const size_t n_layers = 1 + g.n_layers;
    if (hashes.size() != n_layers + 7) return;
    const char* mixer = hashes.back() == 0x01010101u ? "mid" : hashes.back() == 0x02020202u ? "split" :
                        hashes.back() == 0x03030303u ? "regular" : "unknown";
    std::string parts;
    for (size_t i = 0; i < n_layers; ++i) {
        char buf[19];
        std::snprintf(buf, sizeof buf, " %016llx", (unsigned long long) hashes[i]);
        parts += buf;
    }
    basalt::log::raw("BOUNDARY layers %s %d %lld count=%zu%s\n", route, slot, (long long) pos,
                     n_layers, parts.c_str());
    basalt::log::raw("BOUNDARY mix2 %s %d %lld hc0=%016llx mixer=%016llx hc1=%016llx graph=%s\n", route, slot,
                     (long long) pos, (unsigned long long) hashes[n_layers],
                     (unsigned long long) hashes[n_layers + 1], (unsigned long long) hashes[n_layers + 2], mixer);
    if (std::strcmp(mixer, "split") != 0)
        basalt::log::raw("BOUNDARY proj2 %s %d %lld packed=%016llx actual=%016llx regular=%016llx\n",
                         route, slot, (long long) pos, (unsigned long long) hashes[n_layers + 3],
                         (unsigned long long) hashes[n_layers + 4], (unsigned long long) hashes[n_layers + 5]);
}

// one batch window over the active slots only (row t is the t-th active slot): an idle slot is not touched,
// so it keeps the conversation it holds
bool QfnRuntime::batch_step(bool beside_prefill) {
    return batch_step(beside_prefill, -1);
}

bool QfnRuntime::batch_step(bool beside_prefill, int seal_donor) {
    observe_scheduler(beside_prefill ? SchedulerPhase::overlap : SchedulerPhase::batch_decode);
    constexpr int MR = basalt::kernels::kVerifyMaxT;
    int MB = std::min(MR, ver.max_t());
    if (shared_pages) {
        const auto shape = basalt::kernels::qsa_real_shapes();
        const auto width = basalt::kernels::qsa_selection_width(ss.max_cells, shape);
        // Selection emits whole index blocks followed by the current tail.
        const auto pages_per_row = (width + shape.page_size - 1) / shape.page_size;
        const auto resident = ss.qsa_states[ss.qsa_primary()].n_slots;
        MB = (int) std::min<int64_t>(MB, resident / pages_per_row);
        if (MB < 1) {
            std::printf("ERR shared KV: residency cannot fit one verifier row\n");
            return false;
        }
    }
    int S = 0;
    int rows[MR] = {};
    int64_t pos[MR] = {};
    // the elastic KV: each slot's next cells backed ahead of its windows; beside a prompt read only from free
    // VRAM, and a slot that needs more than that waits for the read to end
    std::vector<uint8_t> kv_wait(bs.size(), 0);
    if (kv_floor > 0)
        for (int b = 0; b < (int) bs.size(); ++b) {
            if (!bs[(size_t) b].active) continue;
            basalt::core::SessionState& u = *bslot_ss[0][(size_t) b];
            const int64_t backed = basalt::core::session_kv_cells(u), at = bs[(size_t) b].p;
            if (at + 2 * MR + 64 <= backed) continue;
            std::string ke;
            if (!ov_active && ba_job) { ba_thr.join(); ba_job = false; }   // its copies land before the drain
            if (kv_fit(u, at + kKvGrowCells, ke, !ov_active, at + 2 * MR + 64)) continue;
            if (!ke.empty() && kv_short) {   // the expert cache's floor: this slot's reply ends here
                BSlot& sl = bs[(size_t) b];
                basalt::log::warn("basalt batch", "slot %d stopped at %lld cells: %s", b, (long long) at, ke.c_str());
                std::printf("BDONE %d %lld length %.1f %lld %lld\n", b, (long long) sl.produced,
                            std::chrono::duration<double, std::milli>(Clock::now() - sl.t0).count(),
                            (long long) sl.drafts_accepted, (long long) sl.drafts_offered);
                sl.active = false;
                sl.cached = o.prompt_cache > 0;   // its sessions hold sl.ids
                sl.idle_busy = busy_now();
                sl.guard.reset();
                kv_wait[(size_t) b] = 1;
                continue;
            }
            if (!ke.empty()) { std::printf("ERR %s\n", ke.c_str()); return false; }
            if (at + 2 * MR > backed) kv_wait[(size_t) b] = 1;
        }
    bool have_prompt = false, have_decode = false;
    for (size_t b = 0; b < bs.size(); ++b) {
        auto& slot = bs[b];
        if (!slot.active || kv_wait[b]) continue;
        if (slot.short_prompt.empty()) {
            have_decode = true;
        } else if (!beside_prefill && slot.stop) {
            if (!settle_shared_slot((int) b, false)) {
                std::printf("ERR shared KV: cancelled prompt cleanup failed: %s\n", err.c_str());
                return false;
            }
            slot = BSlot{};
            std::printf("BDONE %zu 0 cancel 0 0 0\n", b);
            std::fflush(stdout);
        } else {
            have_prompt = true;
        }
    }
    const bool prompt = !beside_prefill && have_prompt && (!have_decode || !next_batch_prefers_decode);
    next_batch_prefers_decode = prompt;
    if (prompt) observe_scheduler(have_decode ? SchedulerPhase::overlap : SchedulerPhase::prefill);

    const std::vector<int32_t>* image_rope = nullptr;
    auto context = basalt::kernels::rope_context();
    size_t first_skipped = bs.size();
    size_t next = shared_pages ? batch_cursor : 0;
    for (size_t scanned = 0; scanned < bs.size() && S < MB; ++scanned) {
        const size_t b = next;
        next = (next + 1) % bs.size();
        if (!bs[b].active || kv_wait[b] || prompt == bs[b].short_prompt.empty()) continue;
        if (prompt && S > 0 && cached_adapter((int) b) != cached_adapter(rows[0])) {
            if (first_skipped == bs.size()) first_skipped = b;
            continue;
        }
        const auto* sequence = shared_pages ? shared_sequences[b].get() : nullptr;
        const auto* table = sequence ? &sequence->image_rope : nullptr;
        const auto row_context = sequence ? sequence->rope_context : context;
        const bool image = table && !table->empty();
        if (S > 0 && (image || image_rope || row_context != context)) {
            if (first_skipped == bs.size()) first_skipped = b;
            continue;
        }
        context = row_context;
        if (image) image_rope = table;
        rows[S] = (int) b;
        pos[S] = bs[b].p;
        ++S;
    }
    if (shared_pages) batch_cursor = first_skipped == bs.size() ? next : first_skipped;
    if (S == 0) {
        decode_rows.reset();
        return true;
    }

    // Captured decode and commit graphs read the same device address. Shared prefill
    // only calls this at chunk boundaries, so it can resume after we restore its table.
    const bool switched = shared_pages && (image_rope
        ? mrope_identity || *image_rope != mrope_host
        : !mrope_identity);
    std::vector<int32_t> identity;
    if (switched && !image_rope) {
        identity.resize(mrope_host.size());
        for (size_t i = 0; i < identity.size(); ++i) identity[i] = (int32_t) (i / 3);
    }
    const auto& table = image_rope ? *image_rope : switched ? identity : mrope_host;
    auto upload = [&](const std::vector<int32_t>& values) {
        const basalt::core::OnDevice on(0);

        return cudaDeviceSynchronize() == cudaSuccess &&
               cudaMemcpy(d_mrope, values.data(), values.size() * sizeof(values[0]),
                          cudaMemcpyHostToDevice) == cudaSuccess;
    };
    if (switched && !upload(table)) {
        std::printf("ERR shared KV: unable to bind the decode rotary table\n");
        return false;
    }
    if (shared_pages && (switched || image_rope) && basalt::core::exp_flag("shared_rope_audit")) {
        const auto at = (size_t) pos[0] * 3;
        if (at + 2 < table.size())
            basalt::log::info("basalt rope audit", "%s slot=%d cell=%lld sees %d,%d,%d rows=%d",
                              image_rope ? "image" : "text", rows[0], (long long) pos[0],
                              table[at], table[at + 1], table[at + 2], S);
    }
    if (switched && !beside_prefill) {
        mrope_host = table;
        mrope_identity = image_rope == nullptr;
    }
    const bool tune = tune_decode_rows && S >= 2 && !beside_prefill && !ov_active && !image_rope &&
        !vision_decode_lease.load() &&
        std::count_if(bs.begin(), bs.end(), [](const BSlot& slot) { return slot.active; }) == S;
    const basalt::kernels::RopeContextScope scope(context);
    const bool ok = prompt ? batch_prompt_rows(S, MB, rows, pos) : batch_rows(S, MB, rows, pos, tune, seal_donor, beside_prefill);
    if (switched && beside_prefill && !upload(mrope_host)) {
        std::printf("ERR shared KV: unable to restore the prefill rotary table\n");
        return false;
    }
    return ok;
}

bool QfnRuntime::batch_prompt_rows(int slots, int budget, const int* rows, const int64_t* pos) {
    pcie_state = "idle";
    pcie_applied_q8 = 0;
    ver.pause_cold_policy();
    if (!ver.prepare_batch_pcie(0, -1, 0.0, 0.0, err)) {
        std::printf("ERR %s\n", err.c_str());
        return false;
    }
    constexpr int max_rows = basalt::kernels::kVerifyMaxT;
    int lens[max_rows] = {};
    int32_t tokens[max_rows] = {};
    int total = 0;
    for (int i = 0; i < slots; ++i) {
        const auto& pending = bs[(size_t) rows[i]].short_prompt;
        const int remaining_slots = slots - i;
        const int share = (budget - total + remaining_slots - 1) / remaining_slots;
        const int count = std::min(share, (int) pending.size() - 1);
        lens[i] = count;
        std::copy_n(pending.begin(), count, tokens + total);
        total += count;
    }
    if (!xq_drain()) {
        std::printf("ERR an adaptive refill failed before a grouped prompt window\n");
        return false;
    }
    drive.d.layers = 0;
    drive.d.experts = 0;
    drive.d.failed = false;
    drive.d.cpu_lora_rows = ver.batch_adapter_scales();
    const bool verified = ver.run_slot_segs(rows, lens, slots, tokens, pos, win_pool_fn, win_pool_user, nullptr, err);
    drive.d.cpu_lora_rows = nullptr;
    if (!verified || drive.d.failed || !ver.commit_slots(lens, err)) {
        std::printf("ERR grouped prompt: %s\n", drive.d.failed && drive.d.fail ? drive.d.fail : err.c_str());
        return false;
    }
    const float* residual = batch_spec ? mtp.keep_rows(ver.final_R_all(), total, err) : nullptr;
    if (batch_spec && residual == nullptr) {
        std::printf("ERR grouped prompt: %s\n", err.c_str());
        return false;
    }
    const int64_t stride = (int64_t) g.hc * g.n_embd;
    int offset = 0;
    for (int i = 0; i < slots; ++i) {
        const int b = rows[i];
        auto& slot = bs[(size_t) b];
        auto& pending = slot.short_prompt;
        const int count = lens[i];
        if (batch_spec) {
            mtp.set_ple_session(bslot_ss[0][(size_t) b].get());
            if (!mtp.catch_up(b, residual + offset * stride, pending.data() + 1, count, pos[i], err)) {
                std::printf("ERR grouped prompt draft: %s\n", err.c_str());
                return false;
            }
        }
        slot.ids.insert(slot.ids.end(), pending.begin(), pending.begin() + count);
        if (slot.sfx)
            for (int j = 1; j <= count; ++j) slot.sfx->append(pending[(size_t) j]);
        pending.erase(pending.begin(), pending.begin() + count);
        slot.p += count;
        slot.x = pending.front();
        offset += count;
        if (pending.size() == 1) {
            pending.clear();
            slot.t0 = Clock::now();
            const double ms = std::chrono::duration<double, std::milli>(slot.t0 - slot.prompt_started).count();
            std::printf("BPF %d %lld %lld %.1f\n", b, (long long) (slot.p + 1 - slot.prompt_reused),
                        (long long) slot.prompt_reused, ms);
        }
    }
    if (batch_spec && !mtp.idle(err)) {
        std::printf("ERR grouped prompt draft: %s\n", err.c_str());
        return false;
    }
    if (slots > 1) basalt::log::info("basalt batch", "grouped prompt: %d slots, %d rows", slots, total);
    std::fflush(stdout);
    return true;
}

bool QfnRuntime::batch_rows(int S, int MB, int* rows, int64_t* pos, bool tune, int seal_donor, bool beside_prefill) {
    constexpr int MR = basalt::kernels::kVerifyMaxT;
    int R = 0;
    int lens[MR] = {}, n_keep[MR] = {}, r0s[MR] = {};
    int32_t tok[MR] = {}, outb[MR] = {};
    int64_t p0s[MR] = {};
    std::vector<int32_t> drafts[MR];
    std::fill_n(lens, S, 1);
    bool scripted = false;
    for (int sg = 0; sg < S; ++sg) scripted = scripted || !bs[(size_t) rows[sg]].script.empty();
    bool sample_refresh = refresh_enabled && batch_adapt && !scripted && !beside_prefill &&
                          !ov_active && !vision_decode_lease.load() && stages.empty();
    if (refresh_enabled) {
        basalt::qwen4exp::ExpertRefresh::Cohort cohort;
        for (size_t b = 0; sample_refresh && b < bs.size(); ++b) {
            const auto& sl = bs[b];
            if (!sl.active) continue;
            if (sl.stop || !sl.short_prompt.empty() || std::find(rows, rows + S, int(b)) == rows + S) {
                sample_refresh = false;
                break;
            }
            cohort.emplace_back(int(b), sl.t0.time_since_epoch().count());
        }
        sample_refresh = sample_refresh && cohort.size() == size_t(S);
        if (sample_refresh) refresh.membership(std::move(cohort));
        else refresh.reset();
    }
    const bool real = batch_spec && !scripted;
    tune = tune && real && MB > S;
    const bool measure_batch = scheduler_enabled && S >= 2 && scheduler_phase == SchedulerPhase::batch_decode;
    const auto tune_start = tune || measure_batch ? Clock::now() : Clock::time_point{};
    bool limited = false;
    int order[MR] = {};
    double emitted[MR] = {};
    if (!tune) {
        decode_rows.reset();
        scheduler_trial_rows = 0;
    }
    scheduler_hard_rows = MB;
    if (real) {
        // each slot's window as the solo rule makes it (the drafts that clear the cumulative or min-p cut, or a
        // prompt-lookup run the policy prefers); the rows beyond the budget go to the slots whose last kept draft is the
        // least likely to be accepted
        int Tw[MR] = {};
        float val[MR][8] = {};
        for (int sg = 0; sg < S; ++sg) {
            BSlot& sl = bs[(size_t) rows[sg]];
            int T = 1;
            while (T < S_mtp && T - 1 < sl.n_dr && basalt::core::draft_keep(sl.dprob, T - 1, sl.cum.th())) ++T;
            sl.from_sfx = false;
            sl.sk = 0;
            if (sl.sfx && sl.n_dr > 0) {
                sl.sk = sl.sfx->propose(S_all - 1, sl.sbuf);
                sl.smatch = sl.sfx->last_match();
                if (sl.sk > 0 && sl.sbuf[0] == sl.dr[0]) {
                    const basalt::spec::DraftPolicy::Pick pk = bpolicy->choose(T, sl.sk, sl.smatch);
                    if (pk.lookup) { T = pk.t; sl.from_sfx = true; }
                }
            }
            const int64_t room = slot_cap[(size_t) rows[sg]] - sl.p - 1;
            T = (int) std::max<int64_t>(1, std::min<int64_t>(T, room));
            Tw[sg] = T;
            float c = 1.0f;
            const double q = sl.from_sfx ? bpolicy->lookup_rate(sl.smatch) : 0.0;
            for (int j = 0; j + 1 < 8; ++j) {   // val[j]: the chance drafts 0..j are all accepted
                c *= sl.from_sfx ? (float) q : basalt::core::draft_cum_acc(sl.dprob[j]);
                val[sg][j] = c;
            }
        }
        int sum = 0;
        for (int sg = 0; sg < S; ++sg) sum += Tw[sg];
        if (tune) {
            for (int sg = 0; sg < S; ++sg) order[sg] = sg;
            sort_small(order, S, [&](int a, int b) { return rows[a] < rows[b]; });
            uint64_t cohort = 1469598103934665603ull;
            for (int i = 0; i < S; ++i) {
                const int sg = order[i], b = rows[sg];
                cohort = (cohort ^ (uint64_t) b) * 1099511628211ull;
                cohort = (cohort ^ (uint64_t) bs[(size_t) b].t0.time_since_epoch().count()) * 1099511628211ull;
                cohort = (cohort ^ (uint64_t) (pos[sg] / 32768)) * 1099511628211ull;
            }
            const int pressure = scheduler_pressure_class();
            cohort = (cohort ^ (uint64_t) pressure) * 1099511628211ull;
            uint64_t workload = 0;
            const bool queue_known = scheduler_warm_start &&
                Clock::now() - scheduler_pressure.received <= std::chrono::seconds(4);
            if (scheduler_warm_start && !queue_known)
                cohort = (cohort ^ 0xffu) * 1099511628211ull;
            if (queue_known) {
                const auto range = std::minmax_element(pos, pos + S);
                uint64_t adapters = 0;
                for (int sg = 0; sg < S; ++sg) {
                    const auto mode = cached_adapter(rows[sg]);
                    if (mode) adapters += 1ull << (8 * (mode - 1));
                }
                workload = 1469598103934665603ull;
                for (const uint64_t feature : {(uint64_t) S, (uint64_t) MB, (uint64_t) (*range.first / 32768),
                         (uint64_t) (*range.second / 32768), adapters, (uint64_t) pressure})
                    workload = (workload ^ feature) * 1099511628211ull;
                if (rope_context_profiles)
                    workload = (workload ^ basalt::kernels::rope_context_index()) * 1099511628211ull;
            }
            MB = decode_rows.choose(cohort, S, MB, sum, workload, ver.cold_probe());
            limited = MB < std::min(scheduler_hard_rows, sum);
            scheduler_trial_rows = decode_rows.trial();
            if (workload && decode_rows.starting_trial())
                basalt::log::info("basalt batch", "decode profiling %016llx: trying %d rows (%s)",
                                  (unsigned long long) workload, decode_rows.trial(),
                                  decode_rows.trial_from_profile() ? "remembered" : "neighbor");
        }
        if (sum > MB) {
            // every slot keeps one row, and none takes more than an equal share of the window unless the others
            // want less: the slots wanting least are served in full, the rest split what is left
            int ord[MR];
            for (int sg = 0; sg < S; ++sg) ord[sg] = sg;
            sort_small(ord, S, [&](int x1, int x2) { return Tw[x1] < Tw[x2]; });
            int left_rows = MB;
            for (int i = 0; i < S; ++i) {
                const int share = std::max(1, (left_rows + (S - i) - 1) / (S - i));
                Tw[ord[i]] = std::min(Tw[ord[i]], share);
                left_rows -= Tw[ord[i]];
            }
            sum = 0;
            for (int sg = 0; sg < S; ++sg) sum += Tw[sg];
        }
        while (sum > MB) {
            int pick = -1;
            for (int sg = 0; sg < S; ++sg)
                if (Tw[sg] > 1 && (pick < 0 || val[sg][Tw[sg] - 2] < val[pick][Tw[pick] - 2])) pick = sg;
            --Tw[pick];
            --sum;
        }
        for (int sg = 0; sg < S; ++sg) {
            BSlot& sl = bs[(size_t) rows[sg]];
            lens[sg] = Tw[sg];
            const int32_t* src = sl.from_sfx ? sl.sbuf : sl.dr;
            drafts[sg].assign(src, src + (Tw[sg] - 1));
        }
    } else {   // the rows beyond one per slot go to the scripted slots, as many drafts as the script and the context allow
        int extra = MB - S;
        const int first = (int) (bs[(size_t) rows[0]].rng() % (uint64_t) S);
        for (int i = 0; i < S && extra > 0; ++i) {
            const int sg = (first + i) % S;
            BSlot& sl = bs[(size_t) rows[sg]];
            if (sl.script.empty()) continue;
            const int64_t avail = (int64_t) sl.script.size() - sl.produced;
            const int64_t room = slot_cap[(size_t) rows[sg]] - sl.p - 2;
            const int want = (int) std::min<int64_t>({(int64_t) (sl.rng() % (uint64_t) (extra + 1)), avail, room});
            if (want <= 0) continue;
            drafts[sg].assign(sl.script.begin() + sl.produced, sl.script.begin() + sl.produced + want);
            if (sl.rng() % 2 == 0) {   // a wrong draft at a random place
                const size_t c = (size_t) (sl.rng() % (uint64_t) want);
                drafts[sg][c] = (int32_t) ((drafts[sg][c] + 1 + sl.rng() % 100) % n_vocab);
            }
            lens[sg] += want;
            extra -= want;
        }
    }
    for (int sg = 0; sg < S; ++sg) {
        r0s[sg] = R;
        tok[R] = bs[(size_t) rows[sg]].x;
        for (size_t j = 0; j < drafts[sg].size(); ++j) tok[R + 1 + (int) j] = drafts[sg][j];
        R += lens[sg];
    }
    // the penalty histories, one per row: a slot's row j follows the tokens its state holds, the fed-back token and
    // the drafts before it, as a solo window's row does (penalty_rows); a slot without penalties never reads its rows
    int pen_h = 0;
    for (int sg = 0; sg < S; ++sg) pen_h = std::max(pen_h, bs[(size_t) rows[sg]].pen_n);
    if (pen_h > 0) {
        for (int sg = 0; sg < S; ++sg) {
            const BSlot& sl = bs[(size_t) rows[sg]];
            basalt::kernels::penalty_rows(sl.ids.data(), (int64_t) sl.ids.size(), tok + r0s[sg], lens[sg], pen_h,
                                          hist_stage.data() + (size_t) r0s[sg] * (size_t) pen_h);
        }
        const basalt::core::OnDevice on_h(hist_dev);
        if (cudaMemcpy(d_hist, hist_stage.data(), (size_t) R * (size_t) pen_h * sizeof(int32_t),
                       cudaMemcpyHostToDevice) != cudaSuccess) {
            std::printf("ERR batch: the penalty histories could not be staged\n");
            return false;
        }
    }
    ver.set_batch_history(pen_h > 0 ? d_hist : nullptr, pen_h);
    const bool was_busy = basalt::core::progress().busy.load();
    basalt::core::progress().busy.store(true);
    drive.d.layers = 0;
    drive.d.experts = 0;
    drive.d.failed = false;
    if (!ov_active) apply_pending(false);
    if (batch_adapt && !ov_active) {
        // the tier follows what all the slots' rows route: a round every --adapt-every windows.  Its steps
        // are taken once their copies are done; the copies out of the RAM tier (which may read the experts
        // file) are queued from a worker thread beside the windows, so no window waits for one.
        const Clock::time_point ta = Clock::now();
        bool ok = true, acted = false;
        ++ba_win;
        if (ba_job && ba_thr.finished()) { ba_thr.join(); ba_job = false; }
        if (!ba_job) {
            if (xq_stage != 0) {
                if (cudaEventQuery(adapt_ev) == cudaSuccess) {
                    const int was = xq_stage;
                    ok = xq_advance(true);
                    if (ok && was == 1 && xq_stage == 2) {
                        ba_thr.run([&] { ver.flush_post_launch(); });
                        ba_job = true;
                    }
                    acted = true;
                }
            } else {
                std::vector<Swap> ranked;
                if (sample_refresh && refresh.ready() && refresh_safe()) {
                    rank_refresh(ranked);
                    refresh.attempted();
                }
                if (!ranked.empty() || ba_win % o.adapt_every == 0) {
                    const int64_t np0 = xq_noplace;
                    ok = ranked.empty() ? xq_round() : xq_round(&ranked, true);
                    ba_swaps += (int64_t) xq.size();
                    ba_noplace += xq_noplace - np0;
                    ++ba_rounds;
                    acted = true;
                }
            }
        }
        std::string perr;
        if (ok && acted && !ver.dm_presync(perr)) basalt::log::warn("basalt serve", "%s", perr.c_str());
        if (!ok) { std::printf("ERR an adaptive refill failed\n"); return false; }
        ba_ms += std::chrono::duration<double, std::milli>(Clock::now() - ta).count();
        if (ba_win % 2000 == 0 && ba_win > 0) {   // the swap rate and the hit rate over the last 2000 windows
            const int64_t h = drive.d.cache_hits, m = drive.d.multi_misses;
            basalt::log::info("basalt batch adapt", "window %lld: %lld swaps in %lld rounds, VRAM hits %.2f and CPU "
                                 "experts %.2f per layer-window", (long long) ba_win, (long long) (ba_swaps - ba_swaps_l),
                         (long long) (ba_rounds - ba_rounds_l), (double) (h - ba_h_l) / (2000.0 * g.n_layers),
                         (double) (m - ba_m_l) / (2000.0 * g.n_layers));
            ba_swaps_l = ba_swaps; ba_rounds_l = ba_rounds; ba_h_l = h; ba_m_l = m;
        }
    }
    if (bt_windows == 0) {
        bt_start = Clock::now();
        bt_wait0 = ver.ms_wait; bt_pool0 = ver.ms_pool;
        bt_miss0 = drive.d.multi_misses; bt_hits0 = drive.d.cache_hits; bt_pcie0 = drive.d.pcie_experts;
    }
    const bool pcie_clean = measure_batch && !ov_active && !vision_decode_lease.load() &&
        std::none_of(rows, rows + S, [&](int b) { return bs[(size_t) b].stop; });
    static const int pinned_q8 = [] {
        const double pin = basalt::core::exp_flag("pcie_tuner_pin_q8", -1.0);
        return pin >= 0.0 && pin <= 256.0 ? (int) pin : -1;
    }();
    static const double pcie_cap = [] {
        const double cap = basalt::core::exp_flag("pcie_tuner_cap", 1.0);
        return cap >= 0.0 && cap <= 1.0 ? cap : 0.0;
    }();
    const bool cold = pcie_clean && !scripted && pinned_q8 == 46 && ver.batch_cold_mode();
    const bool pcie_enabled = ver.batch_pcie_tunable() && pcie_clean && (!tune || cold);
    uint64_t shape = cold ? 1 + uint64_t(R) + (uint64_t(real) << 8) +
        (uint64_t(basalt::kernels::rope_context_index()) << 9) : 0;
    if (cold) for (int i = 0; i < S; ++i)
        shape = (shape ^ (1 + 4 * uint64_t(rows[i]) + uint64_t(cached_adapter(rows[i])))) * 1099511628211ull;
    if (ver.prepare_cold_policy(shape, decode_rows.trial() != 0, pcie_cap)) decode_rows.reanchor();
    if (!ver.prepare_batch_pcie(pcie_enabled ? R : 0, pinned_q8, main_link_gbps, pcie_cap, err)) {
        std::printf("ERR %s\n", err.c_str());
        return false;
    }
    pcie_state = !pcie_enabled ? "idle" : cold ? "cold_stage" : pinned_q8 >= 0 ? "pinned" :
        ver.batch_pcie_active() ? "layer_budget" : "budget_zero";
    const Clock::time_point w0 = Clock::now();
    // BGEN 0 emits its admission pick in the ordinary verifier before its first segmented row.
    const bool boundary_trace = S == 1 && bs[(size_t) rows[0]].produced == (rows[0] == 0 ? 1 : 0) &&
                                trace_first_row(rows[0], pos[0], R);
    if (boundary_trace) trace_first_row_state("batch", rows[0], pos[0], *bslot_ss[0][(size_t) rows[0]]);
    drive.d.cpu_lora_rows = ver.batch_adapter_scales();
    if (sample_refresh) refresh.begin(host_res.size(), g.n_layers);
    const bool verified = [&] {
        basalt::qwen4exp::ExpertRefreshCapture capture(sample_refresh ? &refresh : nullptr);
        return ver.run_slot_segs(rows, lens, S, tok, pos, win_pool_fn, win_pool_user, outb, err);
    }();
    drive.d.cpu_lora_rows = nullptr;
    if (boundary_trace && verified) trace_first_row_residual("batch", rows[0], pos[0]);
    if (!verified || drive.d.failed) {
        ver.pause_cold_policy();
        std::printf("ERR %s\n", drive.d.failed && drive.d.fail ? drive.d.fail : err.c_str());
        return false;
    }
    const Clock::time_point w1 = Clock::now();
    // per segment: the drafts the picks confirm, then how far the request goes (stop token, limits) within them
    const char* fin_of[MR] = {};
    auto fin_at = [&](const BSlot& sl, int b, int32_t y, int e) -> const char* {   // how the request ends at pick e
        const bool eos = std::find(o.eos_ids.begin(), o.eos_ids.end(), (int64_t) y) != o.eos_ids.end();
        return eos ? "stop" : sl.stop ? "cancel" : sl.produced + e + 1 >= sl.max_new ? "length"
             : sl.p + e + 2 > slot_cap[(size_t) b] ? "length" : nullptr;
    };
    for (int sg = 0; sg < S; ++sg) {
        const BSlot& sl = bs[(size_t) rows[sg]];
        int k = 1;
        while (k < lens[sg] && outb[r0s[sg] + k - 1] == drafts[sg][(size_t) k - 1]) ++k;
        for (int e = 0; e < k; ++e) {
            fin_of[sg] = fin_at(sl, rows[sg], outb[r0s[sg] + e], e);
            if (fin_of[sg] != nullptr) { k = e + 1; break; }
        }
        n_keep[sg] = k;
    }
    // Keep the input of a refused row committed. A dead-end prediction is never emitted or retained.
    int n_emit[MR] = {};
    for (int sg = 0; sg < S; ++sg) {
        n_emit[sg] = n_keep[sg];
        BSlot& sl = bs[(size_t) rows[sg]];
        if (sl.guard == nullptr || !sl.guard->on()) continue;
        const int miss = sl.guard->scan(outb + r0s[sg], n_keep[sg]);
        if (miss < 0) continue;
        const int row = r0s[sg] + miss;
        const auto result = sl.guard->redraw({},
            [&](const std::vector<float>& bias, int32_t& token) {
                return ver.resample_row(row, p0s[sg], bias, token, err);
            },
            [&](std::vector<float>& logits) {
                logits.resize((size_t) n_vocab);
                return ver.copy_logits(row, logits.data());
            }, outb[row]);
        if (result == basalt::program::grammar::Redraw::failed) {
            std::printf("ERR grammar: %s\n", err.empty() ? "masked redraw failed" : err.c_str());
            return false;
        }
        n_keep[sg] = miss + 1;
        const bool dead = result == basalt::program::grammar::Redraw::dead;
        n_emit[sg] = dead ? miss : miss + 1;
        fin_of[sg] = dead ? "grammar_error" : fin_at(sl, rows[sg], outb[row], miss);
    }
    // logprobs: a slot that asked gets a BP line per kept pick, read before the commit and the drafts touch the head
    std::string lp_lines[MR];
    for (int sg = 0; sg < S; ++sg) {
        const int top = bs[(size_t) rows[sg]].lp_top;
        if (top < 0 || n_emit[sg] == 0) continue;
        constexpr int LS = basalt::kernels::kLogprobStride;
        lh_buf.resize((size_t) n_emit[sg] * LS);
        if (!ver.row_logprobs(r0s[sg], n_emit[sg], outb + r0s[sg], top, lh_buf.data())) {
            std::printf("ERR logprobs: the head logits read failed\n");
            return false;
        }
        for (int e = 0; e < n_emit[sg]; ++e)
            lp_lines[sg] += "BP " + std::to_string(rows[sg]) +
                            basalt::program::serve::logprob_fields(lh_buf.data() + (size_t) e * LS, outb[r0s[sg] + e], top) + "\n";
    }
    static const double mtp_trace_slot = basalt::core::exp_flag("shared_mtp_window_trace_slot", -1);
    if (real && mtp_trace_slot >= 0)
        for (int sg = 0; sg < S; ++sg) {
            if (rows[sg] != mtp_trace_slot) continue;
            const auto& sl = bs[(size_t) rows[sg]];
            basalt::log::raw("MTP_BATCH %d %lld %d %d %d %d\n", rows[sg], (long long) sl.p,
                             lens[sg], n_keep[sg], n_emit[sg], (int) sl.from_sfx);
        }
    if (logit_hash)
        for (int sg = 0; sg < S; ++sg)
            for (int e = 0; e < n_keep[sg]; ++e)
                basalt::log::raw("LH %d %lld %016llx\n", rows[sg], (long long) (bs[(size_t) rows[sg]].p + e),
                             (unsigned long long) row_hash(r0s[sg] + e));
    // the commit runs beside the drafts when nothing reads the committed state meanwhile
    const bool overlap = real && !bdigest;
    if (!(overlap ? ver.commit_slots_begin(n_keep, err) : ver.commit_slots(n_keep, err))) {
        std::printf("ERR %s\n", err.c_str());
        return false;
    }
    const Clock::time_point w2 = Clock::now();
    auto msd = [](Clock::time_point a0, Clock::time_point b0) { return std::chrono::duration<double, std::milli>(b0 - a0).count(); };
    bt_run += msd(w0, w1);
    bt_commit += msd(w1, w2);
    ++bt_windows;
    if (shared_pages && configured_adapters() && S > 1) {
        const auto mode = shared_sequences[(size_t) rows[0]]->adapter;
        for (int sg = 1; sg < S; ++sg) {
            if (shared_sequences[(size_t) rows[sg]]->adapter != mode) {
                ++bt_mixed_adapters;
                break;
            }
        }
    }
    bt_rows += R;
    double output_gap_ms = -1.0;
    for (int sg = 0; sg < S; ++sg) {
        const int b = rows[sg];
        BSlot& sl = bs[(size_t) b];
        const int k = n_keep[sg];
        std::string bt = "BT " + std::to_string(b);   // one line per slot and window: every token it kept
        for (int e = 0; e < k; ++e) {
            sl.ids.push_back(tok[r0s[sg] + e]);    // the window fed it: the slot's sessions hold it now
            if (e < n_emit[sg]) bt += " " + std::to_string((int) outb[r0s[sg] + e]);
        }
        if (n_emit[sg] > 0) basalt::protocol::emit_text(lp_lines[sg] + bt + "\n");
        if (n_emit[sg] > 0 && (tune || scheduler_enabled)) {
            const auto emitted_at = Clock::now();
            if (scheduler_enabled && sl.last_emit > sl.t0)
                output_gap_ms = std::max(output_gap_ms, msd(sl.last_emit, emitted_at));
            sl.last_emit = emitted_at;
            if (overlap_settlement) observe_overlap_emission((size_t) b, emitted_at);
        }
        if (tune) emitted[sg] = msd(Clock::time_point{}, sl.last_emit);
        sl.produced += n_emit[sg];
        if (real) {   // the window's verdict on its drafts: the draft-length rule, the lookup history, the policy
            const int a = k - 1, Tw = lens[sg];
            if (Tw > 1 && !sl.from_sfx) sl.cum.observe(sl.dprob, Tw - 1, a);
            if (Tw > 1) sl.acc = 0.8 * sl.acc + 0.2 * ((double) a / (double) (Tw - 1));
            sl.drafts_offered += Tw - 1;
            sl.drafts_accepted += a;
            if (sl.sfx) for (int e = 0; e < n_emit[sg]; ++e) sl.sfx->append(outb[r0s[sg] + e]);
            if (sl.windows > 0 && fin_of[sg] == nullptr)
                bpolicy->observe(sl.from_sfx, Tw, a, sl.smatch, (msd(w0, w2) + bt_draft_last) * (double) Tw / (double) R);
            ++sl.windows;
            bt_slotwin += 1;
            bt_tokens += n_emit[sg];
            bt_dr_off += Tw - 1;
            bt_dr_acc += a;
            p0s[sg] = sl.p;
        }
        if (bdigest) {
            uint64_t part[10] = {};
            slot_digest(b, sl.p + k, part);
            std::printf("BDIG %d %lld", b, (long long) (sl.p + k));
            for (int i = 0; i < 10; ++i) std::printf("%c%llx", i == 0 ? ' ' : ',', (unsigned long long) part[i]);
            std::printf("\n");
        }
        if (fin_of[sg] != nullptr) {
            sl.cached = o.prompt_cache > 0 && std::strcmp(fin_of[sg], "grammar_error") != 0;
            if (!settle_shared_slot(b, sl.cached)) {
                std::printf("ERR shared KV: slot completion failed: %s\n", err.c_str());
                return false;
            }
            const double ms = std::chrono::duration<double, std::milli>(Clock::now() - sl.t0).count();
            std::printf("BDONE %d %lld %s %.1f %lld %lld\n", b, (long long) sl.produced, fin_of[sg], ms,
                        (long long) sl.drafts_accepted, (long long) sl.drafts_offered);
            sl.active = false;
            sl.idle_busy = busy_now();
            sl.guard.reset();
        } else {
            sl.x = outb[r0s[sg] + k - 1];
            sl.p += k;
        }
    }
    std::fflush(stdout);
    const Clock::time_point w3 = Clock::now();
    bt_emit += msd(w2, w3);
    if (real) {
        // the next windows' drafts, one slot at a time on the slot's own draft K/V.  The rows beyond one per
        // slot go to the slots most likely to use them; the others only advance their draft K/V.
        int cont[MR], nc = 0;
        for (int sg = 0; sg < S; ++sg) if (fin_of[sg] == nullptr) cont[nc++] = sg;
        int nfull = std::min(nc, MR - nc);
        sort_small(cont, nc, [&](int x1, int x2) {
            const BSlot& s1 = bs[(size_t) rows[x1]];
            const BSlot& s2 = bs[(size_t) rows[x2]];
            return s1.acc + 0.05 * (double) s1.since_draft > s2.acc + 0.05 * (double) s2.since_draft;
        });
        // A single segment starts at row zero of the verifier buffer bound to MTP.
        const bool direct_draft = shared_pages && S == 1;
        const float* Rw = direct_draft ? ver.final_R_all() : mtp.keep_rows(ver.final_R_all(), R, err);
        if (Rw == nullptr) { std::printf("ERR %s\n", err.c_str()); return false; }
        const int64_t HCN = (int64_t) g.hc * g.n_embd;
        for (int ci = 0; ci < nc; ++ci) {
            const int sg = cont[ci];
            const int b = rows[sg];
            BSlot& sl = bs[(size_t) b];
            const int Tw = lens[sg];
            const int a = n_keep[sg] - 1;
            mtp.set_ple_session(bslot_ss[0][(size_t) b].get());
            sl.n_dr = 0;
            if (b == seal_donor) {
                // Install actual accepted rows and their next tokens. Never
                // create new proposals while this donor is sealing its tail.
                if (!mtp.catch_up(b, Rw + (size_t) r0s[sg] * HCN, outb + r0s[sg],
                                  n_keep[sg], p0s[sg], err)) {
                    std::printf("ERR %s\n", err.c_str());
                    return false;
                }
            } else if (ci < nfull) {
                mtp.set_cum_th(sl.cum.th());
                int nd = 0;
                const bool drafted = direct_draft
                    ? mtp.flush(b, err) && mtp.use_store(b, err) &&
                        mtp.draft_from(Rw, Tw, outb, p0s[sg], a, sl.dr, err, sl.dprob, &nd)
                    : mtp.draft_seq(b, Rw + (size_t) r0s[sg] * HCN, Tw, outb + r0s[sg], p0s[sg], a, sl.dr, err,
                                    sl.dprob, &nd);
                if (!drafted) {
                    std::printf("ERR %s\n", err.c_str());
                    return false;
                }
                sl.n_dr = nd;
                sl.since_draft = 0;
            } else {
                ++sl.since_draft;
                if (!mtp.defer_rows(b, Rw + (size_t) r0s[sg] * HCN, outb + r0s[sg], n_keep[sg], p0s[sg], err)) {
                    std::printf("ERR %s\n", err.c_str());
                    return false;
                }
            }
        }
        mtp.set_ple_session(rsp);
        if (!mtp.idle(err)) { std::printf("ERR %s\n", err.c_str()); return false; }   // (the kept rows are copied)
        bt_draft += msd(w3, Clock::now());
        bt_draft_last = msd(w3, Clock::now());
    }
    if (overlap) {
        const Clock::time_point c0 = Clock::now();
        if (!ver.commit_slots_end(err)) {
            std::printf("ERR %s\n", err.c_str());
            return false;
        }
        bt_commit += msd(c0, Clock::now());
    }
    if (pcie_enabled && (cold || pinned_q8 < 0 || ver.batch_pcie_active() || ver.windows % 32 == 0)) {
        pcie_last_window = ver.batch_pcie_window();
        ++pcie_tuner_windows;
        pcie_tuner_bytes += pcie_last_window.staged_bytes + pcie_last_window.peer_bytes;
        const int misses = pcie_last_window.misses;
        const int staged = pcie_last_window.staged + pcie_last_window.peer_groups;
        pcie_applied_q8 = misses > 0 ? (256 * staged + misses / 2) / misses : 0;
        const double pcie_window_ms = msd(tune_start, Clock::now());
        pcie_window_payload_mbps = pcie_window_ms > 0.0
            ? (long long) ((pcie_last_window.staged_bytes + pcie_last_window.peer_bytes) / (pcie_window_ms * 1000.0) + 0.5) : 0;
        if (cold && ver.windows % 32 == 0)
            basalt::log::info("basalt cold stage", "eligible=%d misses=%d main=%d peer=%d main_bytes=%llu peer_bytes=%llu "
                "main_copy_us=%.1f peer_copy_us=%.1f join_us=%.1f cpu_wait_us=%.1f peer_wait_us=%.1f timed=%d rejected=%d",
                pcie_last_window.eligible, pcie_last_window.misses, pcie_last_window.staged, pcie_last_window.peer_groups,
                (unsigned long long) pcie_last_window.staged_bytes, (unsigned long long) pcie_last_window.peer_bytes,
                pcie_last_window.main_copy_us, pcie_last_window.peer_copy_us, pcie_last_window.join_us,
                pcie_last_window.cpu_wait_us, pcie_last_window.peer_wait_us,
                pcie_last_window.timed_layers, pcie_last_window.rejected_layers);
    } else {
        pcie_applied_q8 = 0;
        pcie_last_window = {};
        pcie_last_window.eligible = -1;
        pcie_window_payload_mbps = 0;
    }
    basalt::core::progress().busy.store(was_busy);
    const double window_ms = tune || measure_batch ? msd(tune_start, Clock::now()) : 0.0;
    if (measure_batch) {
        ++scheduler_batch_windows;
        scheduler_batch_ms += window_ms;
        if (limited) {
            ++scheduler_limited_windows;
            scheduler_limited_ms += window_ms;
        }
    }
    const bool cold_probe = cold && ver.cold_probe();
    const bool complete = std::none_of(fin_of, fin_of + S, [](const char* reason) { return reason != nullptr; });
    const bool pcie_change = cold && ver.observe_cold_policy(output_gap_ms, complete);
    if (pcie_change) decode_rows.reanchor();
    if (tune && !cold_probe && !pcie_change) {
        if (!complete) {
            decode_rows.reset();
        } else {
            int committed[MR] = {};
            double sent[MR] = {};
            for (int i = 0; i < S; ++i) {
                committed[i] = n_keep[order[i]];
                sent[i] = emitted[order[i]];
            }
            const auto result = decode_rows.observe(R, window_ms, committed, sent);
            if (result.candidate)
                scheduler_decision = result.promoted ? "applied" : result.late ? "gap_guard" : "kept_incumbent";
            if (result.candidate)
                basalt::log::info("basalt batch", "decode row budget %d -> %d, trial %.1f vs %.1f tok/s (%s)",
                                  result.prior, result.candidate, result.probe_rate, result.base_rate,
                                  result.promoted ? "applied" : result.late ? "gap guard" : "kept incumbent");
            if (result.profile_key)
                basalt::log::info("basalt batch", "decode profile %016llx: %s %s",
                                  (unsigned long long) result.profile_key,
                                  result.remembered ? "remembered" : "neighbor",
                                  result.promoted ? "validated" : "withdrawn");
        }
    }
    scheduler_rows = R;
    scheduler_output_gap_ms = output_gap_ms;
    if (!batch_on() && scheduler_phase == SchedulerPhase::batch_decode)
        observe_scheduler(SchedulerPhase::idle);
    if (!batch_on() && bt_windows > 0) {
        const double w = (double) bt_windows, wall = msd(bt_start, Clock::now());
        const double L = (double) g.n_layers;
        basalt::log::info("basalt batch", "%lld windows, avg %.2f rows, %.2f ms/window = run %.2f (CUDA0 GPU-reach "
                             "wait %.2f + CPU experts %.2f) + commit %.2f + emit %.2f; per layer-window: CPU experts "
                             "%.2f, VRAM hits %.2f, PCIe %.2f; %.1f rows/s over %.0f ms of wall time (admissions "
                             "included)",
                     (long long) bt_windows, bt_rows / w, (bt_run + bt_commit + bt_emit + bt_draft) / w, bt_run / w,
                     (ver.ms_wait - bt_wait0) / w, (ver.ms_pool - bt_pool0) / w, bt_commit / w, bt_emit / w,
                     (drive.d.multi_misses - bt_miss0) / (w * L), (drive.d.cache_hits - bt_hits0) / (w * L),
                     (drive.d.pcie_experts - bt_pcie0) / (w * L), 1000.0 * bt_rows / std::max(wall, 1e-9), wall);
        const auto pcie_budget = ver.take_batch_pcie_budget_report();
        if (!pcie_budget.empty()) basalt::log::info("basalt PCIe budget", "%s", pcie_budget.c_str());
        if (shared_pages && lora_main)
            basalt::log::info("basalt batch", "%lld mixed adapter windows of %lld",
                              (long long) bt_mixed_adapters, (long long) bt_windows);
        bt_mixed_adapters = 0;
        if (batch_adapt) {
            basalt::log::info("basalt batch adapt", "%lld rounds, %lld swaps queued (%.1f per round), %lld deferred "
                                 "(no free RAM place), %.3f ms/window of host time, peer swaps total %lld",
                         (long long) ba_rounds, (long long) ba_swaps,
                         ba_rounds > 0 ? (double) ba_swaps / (double) ba_rounds : 0.0,
                         (long long) ba_noplace, ba_ms / w,
                         (long long) (peer.valid() ? peer.swaps() : 0));
            ba_swaps = ba_rounds = ba_swaps_l = ba_rounds_l = ba_noplace = 0;
            ba_ms = 0;
        }
        if (bt_slotwin > 0)
            basalt::log::info("basalt batch spec", "%.2f tokens/window/slot (%.2f slots/window, %.2f rows/window), "
                                 "drafts %lld accepted of %lld, draft %.2f ms/window (%.2f ms/slot-window), %.1f "
                                 "tokens/s", (double) bt_tokens / (double) bt_slotwin, (double) bt_slotwin / w,
                         bt_rows / w, (long long) bt_dr_acc, (long long) bt_dr_off, bt_draft / w,
                         bt_draft / (double) bt_slotwin, 1000.0 * (double) bt_tokens / std::max(wall, 1e-9));
        for (size_t k = 0; k <= stages.size(); ++k) {
            const std::string pr = (k == 0 ? ver : stages[k - 1]->ver).profile_report();
            if (!pr.empty()) basalt::log::raw("basalt batch GPU stages, stage %zu (ms/window):%s\n", k + 1, pr.c_str());
        }
        bt_run = bt_commit = bt_emit = bt_draft = 0;
        bt_windows = bt_rows = bt_tokens = bt_slotwin = bt_dr_off = bt_dr_acc = 0;
    }
    if (sample_refresh) refresh.finish(true);
    return true;
}

int QfnRuntime::init_batch() {
    bs = std::vector<BSlot>((size_t) std::max(o.batch, 0));
    // the real MTP drafts in the batch windows (a draft K/V per slot); the scripted test drive keeps its own
    batch_spec = mtp_on && mtp.main_store() > 0 && o.batch > 0;
    S_all = S;
    tune_decode_rows = basalt::core::exp_flag("adaptive_decode_rows", scheduler_enabled ? 1 : 0) > 0;
    bpolicy.emplace(S);   // the lookup-or-MTP choice, costs per row
    bt_draft = 0;
    bt_draft_last = 0;
    bt_slotwin = 0;
    bt_dr_off = 0;
    bt_dr_acc = 0;
    bscript = std::vector<std::pair<std::vector<int32_t>, uint64_t>>((size_t) std::max(o.batch, 0));
    bdigest = basalt::core::exp_flag("concur5_digest", 0) != 0;
    // concur9_logit_hash: a hash of the head logits of every accepted row, on stderr (solo and batch alike)
    logit_hash = basalt::core::exp_flag("concur9_logit_hash", 0) != 0;

    // adaptive tier rounds in the batch windows (routing counts from every row of every slot)
    batch_adapt = adapt_fast && !drive.d.usage.empty();
    ba_win = 0;
    ba_swaps = 0;
    ba_rounds = 0;
    ba_swaps_l = 0;
    ba_rounds_l = 0;
    ba_h_l = 0;
    ba_m_l = 0;
    ba_noplace = 0;
    ba_ms = 0;
    ba_job = false;
    // timing of the batch windows since the slots were last all idle (one stderr line then)
    bt_run = 0;
    bt_commit = 0;
    bt_emit = 0;
    bt_wait0 = 0;
    bt_pool0 = 0;
    bt_miss0 = 0;
    bt_hits0 = 0;
    bt_pcie0 = 0;
    bt_windows = 0;
    bt_rows = 0;
    bt_tokens = 0;
    bt_start = Clock::now();
    admit_slot = -1;               ///< the slot the request being read will continue in (BGEN)
    solo_slot = -1;                ///< SGEN: the slot a solo request runs in, on that slot's own state
    admit_max_new = 0;

    // a prompt read on its own thread beside the slots' windows: the tier stays as it is meanwhile
    ov_active = false;
    ov_post_done = false;

    // ---- --batch-groups: the slot groups pipelined through the stages (--batch-groups G > 1 with a layer split)
    n_pipe = (int) stages.size() + 1;
    piped = o.batch > 0 && o.batch_groups > 1 && n_pipe > 1;
    GS = piped ? o.batch / o.batch_groups : o.batch;

    pg = std::vector<PGroup>((size_t) (piped ? o.batch_groups : 0));
    stage_group = std::vector<int>((size_t) n_pipe, -1);
    pipe_tick = 0;
    rr = 0;
    return 0;
}

}  // namespace basalt::models::qwen4exp::serve
