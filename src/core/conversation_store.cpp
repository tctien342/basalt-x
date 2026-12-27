// src/core/conversation_store.cpp - see include/basalt/core/conversation_store.hpp.
//
// Three kinds of file share one container (little-endian, every offset a multiple of 4096):
//   header (4096 B)       magic, version, file kind, identity, keys, geometry, counts, table and hash-table places
//   section table         one Section per payload part: kind, owner (a checkpoint, the live state, a K/V layer),
//                         offset, bytes, its first block hash, kind fields (a K/V layer's format and extents in its
//                         head section's meta[0..6]; meta[7] one past the first cell a draft layer's pages hold as
//                         written, 0 when not known, which is what a writer that leaves meta[7] zero records)
//   block hashes          one per 1 MiB block of every section, in section order
//   payload               each section at its own aligned offset, zero padded to 4096
// A conversation file `<identity>-<key>.bcs` holds the live tokens, pictures and state, the checkpoint lengths with
// their state files' keys, the K/V layers' shapes, the K/V past its last whole block and the keys of the blocks below.
// A block file `<identity>-b<key>.bcs` holds kBlockCells cells of every K/V layer, a state file `<identity>-s<key>.bcs`
// one checkpoint's state.  Both are keyed by the token prefix they belong to and by their bytes, so a conversation
// written again a few turns on, or another one that starts the same way with the same bytes, refers to the files that
// are there and writes only the new ones.  Block and state files nobody refers to are removed between writes.
// A conversation stores the state of its root checkpoint (the end of the system prompt) and of its last kTurnStates
// turn ends; the checkpoints a stride inside a long prompt and older turn ends are not written.
#include "basalt/core/conversation_store.hpp"
#include "conversation_store_format.hpp"

#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/system.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <new>


namespace basalt::core {


// ------------------------------------------------------------------------------------------------ open and index

ConversationStore::ConversationStore() = default;

ConversationStore::~ConversationStore() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    cv_.notify_all();
    if (thread_.joinable()) thread_.join();
}

bool ConversationStore::open(const std::string& dir, uint64_t identity, uint64_t budget, std::string& error) {
    if (open_) { error = "conversation store: already open"; return false; }
    if (dir.empty() || !basalt::platform::make_dirs(dir)) {
        error = "conversation store: cannot create the directory " + dir;
        return false;
    }
    dir_ = dir;
    identity_ = identity;
    budget_ = budget;
    std::vector<basalt::platform::DirFile> files;
    if (!basalt::platform::list_files(dir_, files)) {
        error = "conversation store: cannot list " + dir;
        return false;
    }
    std::sort(files.begin(), files.end(), [](const auto& a, const auto& b) { return a.mtime < b.mtime; });
    const int64_t now = basalt::platform::file_time_now();
    const std::string prefix = hex16(identity_) + "-";
    for (const auto& f : files) {
        const std::string path = dir_ + "/" + f.name;
        if (f.name.size() > 4 && f.name.compare(f.name.size() - 4, 4, ".tmp") == 0) {
            // a write cut short an hour ago or more (a newer one may be another process's write in progress)
            if (now - f.mtime >= 3600) basalt::platform::remove_file(path);
            continue;
        }
        if (f.name.size() <= 4 || f.name.compare(f.name.size() - 4, 4, kExt) != 0) continue;
        const NameKind nk = name_kind(f.name, prefix);
        if (nk == NameKind::kBlock || nk == NameKind::kState) {   // checked when a conversation reads it
            PartFile& p = parts_[f.name];
            p.bytes = f.bytes;
            p.mtime = f.mtime;
            continue;
        }
        auto e = std::make_unique<Entry>();
        e->id = ++next_id_;
        e->name = f.name;
        e->bytes = f.bytes;
        e->used = ++clock_;
        e->seen = f.mtime;
        e->mine = nk == NameKind::kConversation;
        if (e->mine) {
            std::string why;
            ReadFd rf(path);
            std::vector<uint64_t> hashes;
            bool ok = rf.fd >= 0 && read_index(rf.fd, f.bytes, e->head, e->table, hashes, why) &&
                      e->head.identity == identity_ && e->head.file_kind == kConversationFile;
            if (ok) {
                const Section* ids = nullptr;
                const Section* imgs = nullptr;
                const Section* refs = nullptr;
                for (const Section& s : e->table) {
                    if (s.kind == kIds) ids = &s;
                    if (s.kind == kImgs) imgs = &s;
                    if (s.kind == kRefs) refs = &s;
                    if (s.kind == kCheck) {
                        e->checks.push_back(s.meta[0]);
                        e->check_keys.push_back((uint64_t) s.meta[2]);
                        e->sources.push_back(s.meta[3] == ConversationCheckpoint::kPeriodic ||
                                                     s.meta[3] == ConversationCheckpoint::kRoot
                                                 ? (uint8_t) s.meta[3] : (uint8_t) ConversationCheckpoint::kTurnEnd);
                    }
                }
                ok = ids && imgs && refs && ids->bytes == (uint64_t) e->head.n_ids * 4 &&
                     imgs->bytes == (uint64_t) e->head.n_imgs * sizeof(ConversationImageKey) &&
                     refs->bytes == (uint64_t) e->head.n_blocks * 8 &&
                     (int64_t) e->checks.size() == e->head.n_checks;
                if (ok) {
                    e->ids.resize((size_t) e->head.n_ids);
                    e->imgs.resize((size_t) e->head.n_imgs);
                    e->blocks.resize((size_t) e->head.n_blocks);
                    std::vector<Part> parts(3);
                    parts[0] = {0, ids, ids->bytes, [&](uint64_t at, const uint8_t* p, uint64_t n) {
                                    std::memcpy(reinterpret_cast<uint8_t*>(e->ids.data()) + at, p, n);
                                    return true; }};
                    parts[1] = {0, imgs, imgs->bytes, [&](uint64_t at, const uint8_t* p, uint64_t n) {
                                    std::memcpy(reinterpret_cast<uint8_t*>(e->imgs.data()) + at, p, n);
                                    return true; }};
                    parts[2] = {0, refs, refs->bytes, [&](uint64_t at, const uint8_t* p, uint64_t n) {
                                    std::memcpy(reinterpret_cast<uint8_t*>(e->blocks.data()) + at, p, n);
                                    return true; }};
                    uint64_t read = 0;
                    size_t bad = 0;
                    // not read_bufs_: a load on another thread may be using them
                    std::vector<std::unique_ptr<ConversationStoreBuffer>> bufs;
                    const Read end = read_parts({Source{rf.fd, &hashes}}, parts, read, why, bad, bufs);
                    if (end == Read::kStopped) {   // no read buffer: the files stay, for an open that has one
                        error = "conversation store: cannot index " + dir + " (" + why + ")";
                        return false;
                    }
                    ok = end == Read::kDone;
                }
                ok = ok && key_of(e->ids, e->imgs, e->head.cvec, e->head.wtag, e->head.content) == e->head.key;
                for (int64_t c : e->checks) ok = ok && c > 0 && c <= e->head.n_ids;
            }
            if (!ok) {   // fail closed: a file of this identity that does not check out is removed
                basalt::log::warn("basalt serve", "conversation cache: %s dropped (%s)", f.name.c_str(),
                                  why.empty() ? "its tokens do not match its key" : why.c_str());
                rf.close();
                basalt::platform::remove_file(path);
                ++stats_.dropped;
                continue;
            }
            e->key = e->head.key;
            e->cvec = e->head.cvec;
            e->wtag = e->head.wtag;
            e->content = e->head.content;
            for (uint64_t k : e->blocks) e->refs.push_back(part_name(identity_, 'b', k));
            for (uint64_t k : e->check_keys) e->refs.push_back(part_name(identity_, 's', k));
        }
        entries_.push_back(std::move(e));
    }
    // a conversation whose block or state files are gone is gone too; the rest count their parts
    for (size_t i = 0; i < entries_.size();) {
        Entry& e = *entries_[i];
        bool whole = true;
        for (const auto& r : e.refs) whole = whole && parts_.count(r) != 0;
        if (!whole) {
            basalt::log::warn("basalt serve", "conversation cache: %s dropped (a block or state file is missing)",
                              e.name.c_str());
            basalt::platform::remove_file(dir_ + "/" + e.name);
            entries_.erase(entries_.begin() + (std::ptrdiff_t) i);
            ++stats_.dropped;
            continue;
        }
        for (const auto& r : e.refs) ++parts_[r].refs;
        ++i;
    }
    if (std::FILE* f = basalt::platform::open_file_utf8(dir_ + "/" + hex16(identity_) + kStartsFile, "rb")) {
        char buf[4096];
        for (size_t n; (n = std::fread(buf, 1, sizeof buf, f)) > 0;) starts_.append(buf, n);
        std::fclose(f);
        for (const auto& e : entries_) e->start = e->mine && ("\n" + starts_).find("\n" + e->name + "\n") != std::string::npos;
    }
    open_ = true;
    {
        std::lock_guard<std::mutex> lk(mu_);
        gc_locked(kOrphanAge);
        evict_locked();
    }
    thread_ = std::thread([this] { writer(); });
    return true;
}

// ------------------------------------------------------------------------------------------------ matching

void ConversationStore::each_live(uint32_t cvec, const std::function<void(const std::vector<int32_t>&,
                                                                         const std::vector<ConversationImageKey>&)>& f, uint32_t wtag) const {
    if (!open_) return;
    const uint64_t content = content_of(cvec);
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto& e : entries_)
        if (e->mine && e->cvec == cvec && tag_serves(e->wtag, wtag) && e->content == content && !e->ids.empty()) f(e->ids, e->imgs);
}

ConversationStore::Match ConversationStore::best(const int32_t* prompt, size_t n,
                                                 const std::vector<ConversationImageKey>& images, uint32_t cvec, uint32_t wtag) const {
    Match best;
    if (!open_ || n < 2) return best;
    const uint64_t content = content_of(cvec);
    std::lock_guard<std::mutex> lk(mu_);
    uint64_t best_used = 0;
    for (size_t i = 0; i < entries_.size(); ++i) {
        const Entry& e = *entries_[i];
        if (!e.mine || e.cvec != cvec || !tag_serves(e.wtag, wtag) || e.content != content || e.ids.empty()) continue;
        // the common prefix, in bulk first
        const size_t lim = std::min(e.ids.size(), n - 1);
        size_t common = 0;
        constexpr size_t kChunk = 4096;
        while (common + kChunk <= lim && std::memcmp(e.ids.data() + common, prompt + common, kChunk * 4) == 0) common += kChunk;
        while (common < lim && e.ids[common] == prompt[common]) ++common;
        auto usable = [&](int64_t len) {
            if (len <= 0 || (size_t) len > common) return false;
            // the pictures below `len` must be the same ones at the same places
            size_t j = 0;
            for (const auto& im : images) {
                if (im.start >= len) continue;
                if (j == e.imgs.size() || !(e.imgs[j++] == im)) return false;
            }
            return j == count_imgs_below(e.imgs, len);
        };
        auto consider = [&](int64_t len) {
            if (usable(len) && (len > best.tokens || (len == best.tokens && e.used > best_used))) {
                best = {i, len, e.id};
                best_used = e.used;
            }
        };
        consider((int64_t) e.ids.size());
        for (int64_t c : e.checks) consider(c);
    }
    return best;
}

bool ConversationStore::holds(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& images,
                              uint32_t cvec, uint32_t wtag) const {
    if (!open_) return false;
    const uint64_t content = content_of(cvec);
    const uint64_t key = key_of(ids, images, cvec, wtag, content);
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto& e : entries_)
        if (e->mine && e->key == key && e->ids == ids && e->imgs == images && e->cvec == cvec && e->wtag == wtag && e->content == content) return true;
    return false;
}


// ------------------------------------------------------------------------------------------------ loading

ConversationStore::Entry* ConversationStore::find_entry_locked(const Match& m) const {
    if (m.entry_id == 0) return nullptr;
    if (m.index < entries_.size() && entries_[m.index]->id == m.entry_id) return entries_[m.index].get();
    for (const auto& e : entries_)
        if (e->id == m.entry_id) return e.get();
    return nullptr;
}

void ConversationStore::touch(const Match& m) {
    std::lock_guard<std::mutex> lk(mu_);
    if (Entry* e = find_entry_locked(m)) used_locked(*e);
}

void ConversationStore::used_locked(Entry& e) {
    constexpr int64_t kTouchEvery = 600;   // seconds: a conversation in use need not write its file's time at every turn
    e.used = ++clock_;
    const int64_t now = basalt::platform::file_time_now();
    if (now - e.seen < kTouchEvery) return;
    e.seen = now;
    if (!e.job) basalt::platform::touch_file(dir_ + "/" + e.name);
}

void ConversationStore::use_starts(const int32_t* prompt, size_t n, uint32_t cvec, uint32_t wtag) {
    if (!open_) return;
    const uint64_t content = content_of(cvec);
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto& p : entries_) {
        Entry& e = *p;
        if (!e.start || e.cvec != cvec || e.content != content || !tag_serves(e.wtag, wtag) || e.checks.empty()) continue;
        std::vector<int64_t> at = e.checks;
        std::sort(at.begin(), at.end());
        const size_t text = (size_t) at[at.size() > 1 ? at.size() - 2 : 0];   // behind it stands the read-ahead's own turn
        if (text <= n && text <= e.ids.size() && std::memcmp(e.ids.data(), prompt, text * 4) == 0) used_locked(e);
    }
}

uint64_t ConversationStore::load_bytes(const Match& m, bool kv) const {
    if (m.tokens <= 0) return 0;
    std::lock_guard<std::mutex> lk(mu_);
    const Entry* ep = find_entry_locked(m);
    if (ep == nullptr) return 0;
    const Entry& e = *ep;
    uint64_t n = (uint64_t) m.tokens * 4 * 3, state = 0;
    if (e.job) {
        if (kv) return e.job->image.bytes();   // an upper bound for a copy out of the queue
        state = state_size(e.job->image.live);
        for (const auto& c : e.job->image.checkpoints) state = std::max(state, state_size(c));
        return n + state * 3;   // its K/V stays in the queued image
    }
    for (const Section& s : e.table) {
        if (s.kind >= kGdn && s.kind <= kBlockPos && s.index == kLive) state += s.bytes;
        if (kv && s.kind == kKvRate) {   // the cells up to the match, at most the stored ones
            if (s.meta[0] < 0 || s.meta[1] < 0 || s.meta[2] < 0 || s.meta[3] < 0 || s.meta[4] < 0 || s.meta[5] < 0)
                continue;
            const int64_t limit = m.tokens <= std::numeric_limits<int64_t>::max() - 4
                                      ? m.tokens + 4
                                      : std::numeric_limits<int64_t>::max();
            const int64_t cells = std::max<int64_t>(0, std::min<int64_t>(limit, s.meta[5]));
            const uint64_t per_cell = (uint64_t) s.meta[0] + (uint64_t) s.meta[1] + (uint64_t) s.meta[2] + (uint64_t) s.meta[3];
            n += per_cell * (uint64_t) cells +
                 (uint64_t) s.meta[4] * (uint64_t) (cells / std::max<int64_t>(1, row_cells_) + 1);
        }
    }
    if (state == 0)   // stored as of a checkpoint: its state file's size
        for (uint64_t k : e.check_keys) {
            auto it = parts_.find(part_name(identity_, 's', k));
            if (it != parts_.end()) state = std::max(state, it->second.bytes);
        }
    // the state at the match, once more as its checkpoint, and the root; K/V left in its files passes through the
    // read buffers
    return n + state * 3 + (kv ? 0 : (uint64_t) kReaders * kPiece);
}

void ConversationStore::release_locked(const std::vector<std::string>& refs) {
    for (const auto& r : refs) {
        auto it = parts_.find(r);
        if (it != parts_.end() && it->second.refs > 0) --it->second.refs;
    }
}

void ConversationStore::drop_locked(size_t index, bool keep_file) {
    ++revision_;
    Entry& e = *entries_[index];
    if (e.job) {   // queued: it never reaches the disk
        auto it = std::find(queue_.begin(), queue_.end(), e.job);
        if (it != queue_.end()) {
            queue_bytes_ -= (*it)->bytes;
            queue_.erase(it);
        }
        // a write in progress finishes into a file nobody indexes: the writer removes it (see writer)
    } else {
        if (reading_.count(e.name)) unlinked_[e.name] += e.bytes;
        else if (!keep_file) {
            const auto path = dir_ + "/" + e.name;
            uint64_t bytes = 0;
            if (!basalt::platform::remove_file(path) && basalt::platform::file_size(path, bytes))
                unlinked_[e.name] += bytes;
        }
        release_locked(e.refs);
    }
    entries_.erase(entries_.begin() + (std::ptrdiff_t) index);
}

void ConversationStore::unlink_unread_locked() {
    for (auto it = unlinked_.begin(); it != unlinked_.end();) {
        const std::string& name = it->first;
        const auto again =
            std::find_if(entries_.begin(), entries_.end(), [&](const auto& e) { return e->name == name; });
        // open for a read still, or queued again under the name: the next pass
        if (reading_.count(name) || (again != entries_.end() && (*again)->job)) { ++it; continue; }
        if (again == entries_.end()) {
            const auto path = dir_ + "/" + name;
            uint64_t bytes = 0;
            if (!basalt::platform::remove_file(path) && basalt::platform::file_size(path, bytes)) { ++it; continue; }
        }
        it = unlinked_.erase(it);
    }
}

void ConversationStore::gc_locked(int64_t min_age) {
    const int64_t now = min_age > 0 ? basalt::platform::file_time_now() : 0;
    for (auto it = parts_.begin(); it != parts_.end();) {
        if (it->second.refs > 0 || reading_.count(it->first) || (min_age > 0 && now - it->second.mtime < min_age)) {
            ++it;
            continue;
        }
        const std::string path = dir_ + "/" + it->first;
        uint64_t bytes = 0;
        if (basalt::platform::remove_file(path) || !basalt::platform::file_size(path, bytes)) it = parts_.erase(it);
        else ++it;   // open somewhere (a read in progress): the next pass
    }
}

void ConversationStore::set_budget(uint64_t budget) {
    std::lock_guard<std::mutex> lk(mu_);
    budget_ = budget;
    if (!open_) return;
    evict_locked();
    unlink_unread_locked();
}

uint64_t ConversationStore::most_budget() const {
    std::lock_guard<std::mutex> lk(mu_);
    const uint64_t have = counted_bytes_locked() + basalt::platform::disk_free_bytes(dir_);
    return have > kSpaceFloor ? have - kSpaceFloor : 0;
}

std::string ConversationStore::budget_refusal(uint64_t budget) const {
    if (budget <= budget_) return {};
    const uint64_t most = most_budget();
    if (budget <= most) return {};
    return "at most " + std::to_string(most >> 20) + " MiB fits: the volume of the cache keeps " +
           std::to_string(kSpaceFloor >> 30) + " GiB free";
}

bool ConversationStore::pin(uint64_t name, const std::vector<int32_t>& ids, int64_t deepest, uint32_t cvec, uint32_t wtag) {
    if (!open_ || name == 0 || deepest <= 0 || (size_t) deepest > ids.size()) return false;
    const uint64_t content = content_of(cvec);
    std::lock_guard<std::mutex> lk(mu_);
    Entry* found = nullptr;
    for (const auto& p : entries_) {
        Entry& e = *p;
        if (!e.mine || e.cvec != cvec || e.wtag != wtag || e.content != content || !e.imgs.empty() ||
            e.ids.size() < (size_t) deepest || std::memcmp(e.ids.data(), ids.data(), (size_t) deepest * 4) != 0) continue;
        if ((int64_t) e.ids.size() != deepest && std::find(e.checks.begin(), e.checks.end(), deepest) == e.checks.end()) continue;
        if (e.pin != 0 && e.pin != name) continue;   // another name's
        if (found == nullptr || e.pin == name || (found->pin != name && e.ids.size() < found->ids.size())) found = &e;
    }
    if (found == nullptr) return false;
    found->pin = name;
    found->start = true;
    used_locked(*found);
    for (size_t i = entries_.size(); i-- > 0;)
        if (entries_[i].get() != found && entries_[i]->pin == name) {
            ++stats_.dropped;
            drop_locked(i);
        }
    for (;;) {
        size_t held = 0;
        Entry* oldest = nullptr;
        for (const auto& p : entries_)
            if (p->pin != 0) {
                ++held;
                if (oldest == nullptr || p->used < oldest->used) oldest = p.get();
            }
        if (held <= kPins) break;
        oldest->pin = 0;
    }
    save_starts_locked();
    gc_locked(0);
    unlink_unread_locked();
    return true;
}

bool ConversationStore::is_start(const std::vector<int32_t>& ids, uint32_t cvec, uint32_t wtag) const {
    if (!open_) return false;
    const uint64_t content = content_of(cvec);
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto& e : entries_) {
        if (!e->start || e->cvec != cvec || e->wtag != wtag || e->content != content || e->checks.empty()) continue;
        const size_t deepest = (size_t) *std::max_element(e->checks.begin(), e->checks.end());
        constexpr size_t kReply = 64;   // the read-ahead asks for one token; what a chat adds is longer
        if (ids.size() >= deepest && ids.size() <= deepest + kReply && std::memcmp(ids.data(), e->ids.data(), deepest * 4) == 0) return true;
    }
    return false;
}

// The names of the prompt starts, one a line; a restart reads them.  A file that cannot be written costs a prompt its longer age.
void ConversationStore::save_starts_locked() {
    std::string text;
    for (const auto& e : entries_)
        if (e->start) text += e->name + "\n";
    if (text == starts_) return;
    const std::string path = dir_ + "/" + hex16(identity_) + kStartsFile;
    std::FILE* f = basalt::platform::open_file_utf8(path + ".tmp", "wb");
    if (f == nullptr) return;
    const bool ok = std::fwrite(text.data(), 1, text.size(), f) == text.size();
    if (std::fclose(f) == 0 && ok && basalt::platform::rename_replace(path + ".tmp", path)) starts_ = std::move(text);
}

void ConversationStore::set_ages(int64_t conversation_s, int64_t start_s) {
    std::lock_guard<std::mutex> lk(mu_);
    age_ = conversation_s;
    start_age_ = start_s;
}

size_t ConversationStore::expire(size_t most) {
    std::lock_guard<std::mutex> lk(mu_);
    return open_ ? expire_locked(most) : 0;
}

size_t ConversationStore::expire_locked(size_t most) {
    const int64_t now = basalt::platform::file_time_now();
    std::map<std::string, int64_t> newest;   // of the other identities: their files belong together
    for (const auto& e : entries_)
        if (!e->mine) {
            int64_t& at = newest.try_emplace(e->name.substr(0, 16), e->seen).first->second;
            at = std::max(at, e->seen);
        }
    size_t n = 0;
    for (size_t i = entries_.size(); i-- > 0 && n < most;) {
        const Entry& e = *entries_[i];
        const int64_t age = e.start ? start_age_ : age_;
        if (e.job || age <= 0 || now - (e.mine ? e.seen : newest[e.name.substr(0, 16)]) < age) continue;
        drop_locked(i);
        ++n;
    }
    if (n == 0) return 0;
    stats_.expired += n;
    gc_locked(0);
    unlink_unread_locked();
    save_starts_locked();
    return n;
}

void ConversationStore::evict_locked(uint64_t need) {
    if (need > budget_) return;
    const auto over = [&]() { return counted_bytes_locked() > budget_ - need; };
    if (over()) {   // what nobody uses goes first
        unlink_unread_locked();
        gc_locked(0);
    }
    while (over()) {
        size_t victim = SIZE_MAX;
        const auto sooner = [&](const Entry& a, const Entry& b) {   // a prompt's start after every conversation, a named one last
            if (a.start != b.start) return b.start;
            return (a.pin != 0) != (b.pin != 0) ? b.pin != 0 : a.used < b.used;
        };
        for (size_t i = 0; i < entries_.size(); ++i)
            if (!entries_[i]->job && !reading_.count(entries_[i]->name) &&
                (victim == SIZE_MAX || sooner(*entries_[i], *entries_[victim]))) victim = i;
        if (victim == SIZE_MAX) break;
        drop_locked(victim);
        gc_locked(0);
        ++stats_.evicted;
    }
}

ConversationStore::Cleared ConversationStore::clear(Which which) {
    Cleared out;
    if (!open_) return out;
    std::lock_guard<std::mutex> lk(mu_);
    const uint64_t before = counted_bytes_locked();
    for (size_t i = entries_.size(); i-- > 0;) {
        if (!entries_[i]->mine || (which != Which::kAll && entries_[i]->start != (which == Which::kStarts))) continue;
        drop_locked(i);
        ++out.conversations;
    }
    gc_locked(0);
    unlink_unread_locked();
    save_starts_locked();
    const uint64_t after = counted_bytes_locked();
    out.bytes = before > after ? before - after : 0;
    return out;
}

void ConversationStore::flush(const std::function<void()>& waiting) {
    std::unique_lock<std::mutex> lk(mu_);
    while (!idle_.wait_for(lk, std::chrono::seconds(1), [&] { return queue_.empty() && !busy_; })) {
        if (!waiting) continue;
        lk.unlock();
        waiting();
        lk.lock();
    }
}

ConversationStore::Stats ConversationStore::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    Stats s = stats_;
    s.files = 0;
    s.bytes = 0;
    const int64_t now = basalt::platform::file_time_now();
    std::map<std::string, int> of_starts;   // the block and state files the starts use, and how many of them do
    for (const auto& e : entries_) {
        if (!e->mine) continue;
        ++s.files; s.starts += e->start; s.bytes += e->bytes;
        int64_t& oldest = e->start ? s.oldest_start_s : s.oldest_s;
        oldest = std::max(oldest, now - e->seen);
        if (!e->start) continue;
        s.starts_bytes += e->bytes;
        for (const std::string& r : e->refs) ++of_starts[r];
    }
    for (const auto& [n, p] : parts_) {
        s.bytes += p.bytes;
        if (const auto it = of_starts.find(n); it != of_starts.end() && it->second >= p.refs) s.starts_bytes += p.bytes;
    }
    s.counted = counted_bytes_locked();
    s.budget = budget_;
    s.refused_budget = refused_budget_.load();
    s.refused_volume = refused_volume_.load();
    s.refused_queue = refused_queue_.load();
    return s;
}

uint64_t ConversationStore::counted_bytes_locked() const {
    uint64_t t = 0;
    // The active reservation survives superseding its queued entry. Parts already held by the writer
    // are paid out of its reservation as their on-disk sizes become known, so they count only once.
    for (const auto& e : entries_)
        if (!e->job || e->job.get() != active_write_) t += e->bytes;
    if (active_write_) {
        uint64_t remaining = active_write_->bytes;
        for (const auto& name : active_write_->held) {
            auto it = parts_.find(name);
            if (it != parts_.end()) remaining -= std::min(remaining, it->second.bytes);
        }
        t += remaining;
    }
    for (const auto& [n, p] : parts_) t += p.bytes;
    for (const auto& [n, bytes] : unlinked_) t += bytes;
    return t;
}

uint64_t ConversationStore::evictable_bytes_locked() const {
    uint64_t t = 0;
    std::map<std::string, int> removable_refs;
    for (const auto& e : entries_) {
        if (e->job || reading_.count(e->name)) continue;
        t += e->bytes;
        for (const auto& name : e->refs) ++removable_refs[name];
    }
    for (const auto& [name, part] : parts_)
        if (!reading_.count(name) && part.refs <= removable_refs[name]) t += part.bytes;
    return t;
}

bool ConversationStore::projected_budget_locked(uint64_t need, uint64_t counted) const {
    if (need > budget_) return false;
    const uint64_t room = budget_ - need;
    return counted <= room || counted - std::min(counted, evictable_bytes_locked()) <= room;
}

uint64_t ConversationStore::queued_bytes() const {
    std::lock_guard<std::mutex> lk(mu_);
    return queue_bytes_ + writing_bytes_;
}

bool ConversationStore::takes(uint64_t bytes, uint64_t queue_cap) const {
    if (!open_) return false;
    if (!conversation_queue_takes(queued_bytes(), bytes, queue_cap)) {
        ++refused_queue_;
        return false;
    }
    return true;
}

bool ConversationStore::within_budget(uint64_t bytes) const {
    if (bytes <= budget_) return true;
    ++refused_budget_;
    if (!over_said_.exchange(true))
        basalt::log::warn("basalt serve", "conversation cache: a conversation of %llu MiB is not written to disk: the "
                          "budget is %llu MiB (--conversation-cache-disk-mib)", (unsigned long long) (bytes >> 20),
                          (unsigned long long) (budget_ >> 20));
    return false;
}

bool ConversationStore::within_queue(uint64_t bytes, uint64_t queue_cap) const {
    if (bytes <= queue_cap) return true;
    if (!queue_said_.exchange(true))
        basalt::log::warn("basalt serve", "conversation cache: a conversation of %llu MiB is not written to disk: larger "
                          "than the %llu MiB of RAM a write may hold (--conversation-cache-disk-queue-mib)",
                          (unsigned long long) (bytes >> 20), (unsigned long long) (queue_cap >> 20));
    return false;
}

bool ConversationStore::within_volume(uint64_t bytes, uint64_t queued, uint64_t free_bytes) {
    return free_bytes >= kSpaceFloor && queued <= free_bytes - kSpaceFloor &&
           bytes <= free_bytes - kSpaceFloor - queued;
}

bool ConversationStore::fits(uint64_t bytes, uint64_t queue_cap) const {
    if (!open_ || !within_budget(bytes) || !within_queue(bytes, queue_cap)) return false;
    // the projection: what the folder holds plus what would join it.  fits() is a question and never evicts, so it
    // refuses only when not even evicting everything evictable could make room (put() makes room first).  The
    // figures are captured under mu_; queued_bytes() takes mu_ itself and is called after the lock is released.
    uint64_t counted = 0;
    bool projected = true;
    {
        std::lock_guard<std::mutex> lk(mu_);
        counted = counted_bytes_locked();
        projected = projected_budget_locked(bytes, counted);
    }
    if (!projected) {
        ++refused_budget_;
        if (!over_said_.exchange(true))
            basalt::log::warn("basalt serve", "conversation cache: a conversation of %llu MiB is not written to disk: "
                              "the folder holds %llu MiB of %llu MiB and no eviction can make room "
                              "(--conversation-cache-disk-mib)", (unsigned long long) (bytes >> 20),
                            (unsigned long long) (counted >> 20), (unsigned long long) (budget_ >> 20));
        return false;
    }
    const uint64_t queued = queued_bytes(), free_bytes = basalt::platform::disk_free_bytes(dir_);
    const bool room = within_volume(bytes, queued, free_bytes);
    if (!room) ++refused_volume_;
    if (!room && !full_said_.exchange(true))
        basalt::log::warn("basalt serve", "conversation cache: %s has %.1f GiB free, so conversations are not written "
                          "to disk until it has room (%.0f GiB kept free)", dir_.c_str(), (double) free_bytes / 1073741824.0,
                          (double) kSpaceFloor / 1073741824.0);
    else if (room && full_said_.exchange(false))
        basalt::log::info("basalt serve", "conversation cache: %s has room again", dir_.c_str());
    return room;
}

ConversationStore::PutRoom ConversationStore::put_room(uint64_t bytes, uint64_t queue_cap) const {
    if (!open_) return PutRoom::Closed;
    if (bytes > budget_) return PutRoom::Budget;
    if (bytes > queue_cap) return PutRoom::QueueCap;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!projected_budget_locked(bytes, counted_bytes_locked())) return PutRoom::Budget;
    }
    const uint64_t queued = queued_bytes();
    if (!within_volume(bytes, queued, basalt::platform::disk_free_bytes(dir_))) return PutRoom::Volume;
    if (!conversation_queue_takes(queued, bytes, queue_cap)) return PutRoom::QueueFull;
    return PutRoom::Ok;
}

const char* ConversationStore::room_text(PutRoom room) {
    switch (room) {
        case PutRoom::Ok: return "room";
        case PutRoom::Closed: return "the disk tier is not open";
        case PutRoom::Budget: return "it is larger than the disk budget (--conversation-cache-disk-mib)";
        case PutRoom::QueueCap: return "it is larger than the RAM one write may hold "
                                       "(--conversation-cache-disk-queue-mib)";
        case PutRoom::Volume: return "its files would leave less of the volume free than the floor keeps";
        case PutRoom::QueueFull: return "the conversations waiting for the writer fill that RAM";
    }
    return "it is not written";
}

uint64_t ConversationStore::volume_free() const { return basalt::platform::disk_free_bytes(dir_); }

ConversationSource conversation_image_source(const SavedConversation& image) { return image_source(image); }

ConversationsToStore conversation_cache_to_store(ConversationCache& cache, ConversationStore& store, int64_t shortest,
                                                 const std::function<bool(const SavedConversation&)>& stored,
                                                 const std::function<bool()>& admitted,
                                                 const std::function<void()>& waiting) {
    ConversationsToStore r;
    r.admitted = admitted();
    while (!r.admitted) {
        // one write at most: what the store holds already leaves without one, the rest waits for a later step
        auto image = cache.take_oldest([&](const SavedConversation& c) {
            return (int64_t) c.live.ids.size() >= shortest && c.bytes() <= store.budget() && c.stage_images.empty() &&
                   (r.written == 0 || stored(c));
        });
        if (!image) break;
        if (!stored(*image)) {
            // written here, from the image: one the store does not hold once the write returns goes back to the cache
            std::string error;
            if (!store.write(image_source(*image), error, waiting)) {
                const size_t tokens = image->live.ids.size();
                bool back = true;
                if (image->from_slot) cache.put_slot(std::move(*image), SIZE_MAX);
                else back = cache.put(std::move(*image));
                basalt::log::warn("basalt serve", "conversation cache: %zu tokens not moved to disk (%s); %s", tokens,
                                  error.c_str(), back ? "they stay in RAM" : "dropped");
                break;
            }
            ++r.written;
        }
        ++r.left;
        r.bytes += image->bytes();
        image.reset();
        r.admitted = admitted();
    }
    return r;
}

uint64_t conversation_store_hash_file(const std::string& path, uint64_t seed) {
    uint64_t h = seed, size = 0;
    basalt::platform::file_size(path, size);
    h = conversation_store_hash(&size, sizeof size, h);
    const int fd = basalt::platform::open_fd_utf8(path);
    std::vector<uint8_t> buf((size_t) 64 << 10);
    const uint64_t n = std::min<uint64_t>(buf.size(), size);
    for (int i = 0; i < 16 && fd >= 0 && n > 0; ++i) {
        const uint64_t off = (size - n) / 15 * (uint64_t) i;
        if (!basalt::platform::pread_all(fd, buf.data(), n, off)) break;
        h = conversation_store_hash(buf.data(), (size_t) n, h);
    }
    basalt::platform::close_fd(fd);
    return h;
}

}  // namespace basalt::core
