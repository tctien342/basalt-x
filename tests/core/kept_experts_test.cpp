// tests/core/kept_experts_test.cpp - the expert copy that stays in a RAM file: used again when whole and the same pack's, else freed.
#include "basalt/core/kept_experts.hpp"
#include "basalt/core/shared_experts.hpp"
#include "basalt/platform/memory.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <unistd.h>

using namespace basalt::core;

static int fails = 0;
static void check(bool ok, const char* what) {
    if (!ok) { ++fails; std::fprintf(stderr, "FAIL: %s\n", what); }
}

int main() {
    if (!std::filesystem::is_directory("/dev/shm")) return 77;
    const std::string file = "/dev/shm/basalt-kept-test-" + std::to_string(getpid());
    constexpr int64_t kExperts = 6;
    constexpr uint64_t kOne = 5000, kBytes = kExperts * kOne;
    const basalt::platform::FileIdentity pack{1, 2, 3, 4};
    std::vector<uint64_t> offsets;
    for (int64_t i = 0; i < kExperts; ++i) offsets.push_back((uint64_t) i * kOne);
    const auto bytes = [](size_t) { return kOne; };
    const auto make = [&] {
        RamAllocation a;
        if (!a.allocate_shared(kBytes, SharedExperts::tail_bytes(kExperts), file)) return false;
        for (uint64_t i = 0; i < kBytes; ++i) a.data()[i] = (uint8_t) (i * 7 + i / 251);
        auto* s = (SharedExperts*) a.tail();
        s->magic = SharedExperts::kMagic;
        s->n_layers = 2; s->n_expert = kExperts / 2;
        s->file_dev = pack.dev; s->file_ino = pack.ino; s->file_bytes = pack.bytes; s->file_mtime_ns = pack.mtime_ns;
        s->copy_bytes = kBytes;
        for (int64_t i = 0; i < kExperts; ++i) s->places()[i] = {offsets[(size_t) i], kOne, expert_sum(a.data() + offsets[(size_t) i], kOne)};
        s->epoch.store(1);
        return true;
    };
    const auto taken = [&](const basalt::platform::FileIdentity& of, bool stays) {
        KeptExperts kept;
        kept.open(file, kExperts);
        RamAllocation a;
        const bool ok = kept.take(of, offsets, kBytes, bytes, a);
        if (ok) check(a.data()[kOne + 3] == (uint8_t) ((kOne + 3) * 7 + (kOne + 3) / 251), "the bytes are the ones left there");
        kept.stays = stays;
        kept.at_exit();
        return ok;
    };
    check(!taken(pack, true), "no file: nothing to take");
    check(make() && taken(pack, true), "a whole copy is used again");
    check(taken(pack, true), "and again");
    {
        KeptExperts first, second;
        RamAllocation a, b;
        first.open(file, kExperts);
        second.open(file, kExperts);
        check(!second.take(pack, offsets, kBytes, bytes, b) && first.take(pack, offsets, kBytes, bytes, a), "one engine at a time");
    }
    check(!taken({1, 2, 3, 5}, true), "another pack's is refused");
    check(!taken(pack, true), "and was freed");
    check(make(), "made anew");
    {
        RamAllocation a;
        check(a.open_shared(file, SharedExperts::tail_bytes(kExperts)), "opened");
        a.data()[2 * kOne] ^= 1;
    }
    check(!taken(pack, true), "one changed byte refuses it");
    check(make(), "made anew");
    {
        RamAllocation a;
        check(a.open_shared(file, SharedExperts::tail_bytes(kExperts)), "opened");
        ((SharedExperts*) a.tail())->epoch.store(2);
    }
    check(!taken(pack, true), "a copy that was being changed is refused");
    check(make() && taken(pack, false) && !std::filesystem::exists(file), "without fast-start the file goes at the exit");
    std::filesystem::remove(file);
    return fails != 0;
}
