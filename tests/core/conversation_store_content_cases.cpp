// The disk tier's content digests (ConversationStore::set_profile_content, profile_content_digest): a stored conversation
// meets only the ucen table and adapter files it was computed with, in the running store and after a restart, while a
// base-model conversation stays whatever adapter comes or goes; a file of the format before the digests is dropped.
#include "conversation_store_fixture.hpp"

#include "../../src/core/conversation_store_format.hpp"
#include "basalt/model/lora_weights.hpp"

#include <fstream>

namespace conversation_store_test {

namespace {

struct Loaded {   // what the engine holds behind the profile bits: bit 0 ucen, bits 1.. the adapters
    uint64_t ucen = 100;
    std::array<uint64_t, basalt::model::kLoraAdapters> adapters{};
};

void open_store(ConversationStore& st, const std::string& dir, const Loaded& l) {
    st.set_row_cells(4);
    st.set_profile_content([&l](uint32_t cvec) {
        return basalt::model::profile_content_digest(cvec & 1u ? l.ucen : 0, cvec >> 1, l.adapters, 0);
    });
    std::string err;
    CHECK(st.open(dir, 43, 1ull << 30, err));
}

int64_t met(const ConversationStore& st, const std::vector<int32_t>& ids, uint32_t cvec, uint32_t wtag = 0) {
    std::vector<int32_t> p = ids;
    p.push_back(-5);
    return st.best(p.data(), p.size(), {}, cvec, wtag).tokens;
}

size_t live_ids(const ConversationStore& st, uint32_t cvec) {
    size_t n = 0;
    st.each_live(cvec, [&n](const std::vector<int32_t>&, const auto&) { ++n; });
    return n;
}

}  // namespace

void content_digest_cases(const std::string& dir) {
    std::array<uint64_t, basalt::model::kLoraAdapters> two{};
    two[0] = 7;
    two[1] = 8;
    std::array<uint64_t, basalt::model::kLoraAdapters> swapped = two;
    std::swap(swapped[0], swapped[1]);
    CHECK(basalt::model::profile_content_digest(0, 0, two, 0) == 0);
    CHECK(basalt::model::profile_content_digest(0, 3, two, 0) != basalt::model::profile_content_digest(0, 3, swapped, 0));

    std::vector<int32_t> ids(7000);   // past the checkpoint by more than the live slack: the live end is stored
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = (int32_t) (i * 11 + 1);
    const std::vector<std::pair<uint32_t, uint32_t>> stored = {{0, 0}, {1, 0}, {2, 0}, {2, 9}};   // base, ucen, adapter, weighted
    std::vector<SavedConversation> src;
    for (const auto& [cvec, wtag] : stored) {
        src.push_back(image(ids, {2048}));
        src.back().cvec = cvec;
        src.back().wtag = wtag;
    }
    Loaded loaded;
    loaded.adapters[0] = 1000;
    {
        ConversationStore st;
        open_store(st, dir, loaded);
        for (const SavedConversation& s : src) {
            SavedConversation copy = s;
            CHECK(st.put(std::move(copy), 1ull << 30));
        }
        // the digest is the one at put(), whatever changes while the image waits for the writer
        loaded.adapters[0] = 1001;
        st.flush();
        CHECK(st.stats().written == stored.size());
        CHECK(met(st, ids, 0) == 7000 && met(st, ids, 1) == 7000);
        CHECK(met(st, ids, 2) == 0 && met(st, ids, 2, 9) == 0 && live_ids(st, 2) == 0);
        CHECK(!st.holds(src[2].live.ids, src[2].live.imgs, 2));
        loaded.adapters[0] = 1000;
        CHECK(met(st, ids, 2) == 7000 && live_ids(st, 2) == 1);
        CHECK(st.holds(src[2].live.ids, src[2].live.imgs, 2));
    }
    {   // a restart with the same files: every profile reads back, each its own K/V; other weights miss
        ConversationStore st;
        open_store(st, dir, loaded);
        CHECK(st.stats().files == stored.size() && st.stats().dropped == 0);
        for (size_t i = 0; i < stored.size(); ++i) {
            std::vector<int32_t> p = ids;
            p.push_back(-5);
            const auto m = st.best(p.data(), p.size(), {}, stored[i].first, stored[i].second);
            CHECK(m.tokens == 7000);
            SavedConversation got;
            std::string err;
            CHECK(st.load(m, got, err));
            check_cut(got, src[i], 7000, src[i].live);
        }
        CHECK(met(st, ids, 2, 10) == 0 && met(st, ids, 0, 9) == 0);
    }
    {   // another adapter in the same bit: its conversations miss, the others stay
        Loaded l = loaded;
        l.adapters[0] = 2000;
        ConversationStore st;
        open_store(st, dir, l);
        CHECK(met(st, ids, 2) == 0 && met(st, ids, 2, 9) == 0 && live_ids(st, 2) == 0);
        CHECK(met(st, ids, 0) == 7000 && met(st, ids, 1) == 7000);
    }
    {   // another ucen table: the ucen conversation misses, the ones without it hit
        Loaded l = loaded;
        l.ucen = 101;
        ConversationStore st;
        open_store(st, dir, l);
        CHECK(met(st, ids, 1) == 0 && live_ids(st, 1) == 0);
        CHECK(met(st, ids, 0) == 7000 && met(st, ids, 2) == 7000);
    }
    {   // an unrelated adapter added: nothing is lost
        Loaded l = loaded;
        l.adapters[5] = 3000;
        ConversationStore st;
        open_store(st, dir, l);
        CHECK(st.stats().files == stored.size() && st.stats().dropped == 0);
        CHECK(met(st, ids, 0) == 7000 && met(st, ids, 1) == 7000 && met(st, ids, 2) == 7000 && met(st, ids, 2, 9) == 7000);
    }
    {   // the format before the digests: a file whose header says 3, its header hash right for it, is dropped
        std::vector<basalt::platform::DirFile> files;
        CHECK(basalt::platform::list_files(dir, files));
        size_t forged = 0;
        for (const auto& f : files) {
            if (f.name.size() != 16 + 1 + 16 + 4) continue;   // conversation files (block and state names are one longer)
            std::fstream io(std::filesystem::u8path(dir + "/" + f.name), std::ios::in | std::ios::out | std::ios::binary);
            basalt::core::conversation_store_format::Header h;
            CHECK((bool) io.read(reinterpret_cast<char*>(&h), sizeof h));
            h.version = 3;
            h.header_hash = 0;
            h.header_hash = conversation_store_hash(&h, sizeof h, 7);
            io.seekp(0);
            CHECK((bool) io.write(reinterpret_cast<const char*>(&h), sizeof h));
            ++forged;
        }
        CHECK(forged == stored.size());
        ConversationStore st;
        open_store(st, dir, loaded);
        CHECK(st.stats().files == 0 && st.stats().dropped == stored.size());
        CHECK(met(st, ids, 0) == 0 && met(st, ids, 2) == 0);
    }
    remove_dir(dir);
    {   // quality modes: a stored conversation serves its own mode and the lower ones
        ConversationStore st;
        open_store(st, dir, loaded);
        for (const auto& [ids_of, mode] : {std::pair{ids, 0}, std::pair{std::vector<int32_t>(ids.rbegin(), ids.rend()), 1}}) {
            SavedConversation s = image(ids_of, {2048});
            s.cvec = 0;
            s.wtag = mode_tag(9, mode);
            CHECK(st.put(std::move(s), 1ull << 30));
            st.flush();
            for (int want = 0; want < 3; ++want) CHECK(met(st, ids_of, 0, mode_tag(9, want)) == (mode <= want ? 7000 : 0));
        }
    }
    remove_dir(dir);
}

}  // namespace conversation_store_test
