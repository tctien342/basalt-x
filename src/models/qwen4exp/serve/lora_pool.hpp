// src/models/qwen4exp/serve/lora_pool.hpp - the LoRA adapter pool's decisions (`--lora-lazy`): which bit a new adapter takes, which
// adapters a request needs loaded, which loaded one goes first when room is short, which go idle, how the INFO and LORA lines
// read.  Host only (no CUDA): the engine (lora_pool.cpp) does the loading, unloading and graph dropping these decisions call for.
//
// A bit is the adapter's position in the request's `lora=` mask.  Its life: free -> unloaded <-> loaded -> retiring -> free.  Retiring:
// no new request may name it; once no slot uses it the engine unloads it, purges the conversations computed with it, and frees the bit.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace basalt::models::qwen4exp::serve {

class LoraPool {
public:
    enum class State : uint8_t { free_bit, unloaded, loaded, retiring };
    /// Bits a hot ADD may take: a request's mask bit i is the conversation profile's bit i + 1, and bit 30 is the RoPE profile's.
    static constexpr int kAddBits = 29;
    static constexpr int kBits = 32;

    struct Entry {
        std::string name, file;
        State state = State::free_bit;
        bool runnable = false;   ///< its kinds run in this build (a listed adapter is not loadable)
        bool pinned = false;     ///< loaded at the start, never unloaded
        bool hidden = false;     ///< the engine's own (the loop's): pinned, never requestable
        uint64_t bytes = 0;      ///< its tables on the devices, together
        double last_used = 0;    ///< seconds on the pool's clock: the last time a request admitted it or a slot was found running it
        double loaded_at = 0;
        uint32_t loads = 0;
        double last_load_ms = 0, wait_ms = 0;   ///< the last load's time; the admissions' waits for loads, together
        std::string kinds;       ///< the module kinds it has (the LORA line)
        int modules = 0;
    };

    /// A bit at the start: bit i is the i-th --lora.  `loaded`: its tables are in VRAM now.
    int adopt(const std::string& name, const std::string& file, bool runnable, bool loaded, bool pinned, bool hidden, uint64_t bytes, double now) {
        const int bit = (int) e_.size();
        Entry e;
        e.name = name;
        e.file = file;
        e.runnable = runnable;
        e.state = loaded ? State::loaded : State::unloaded;
        e.pinned = pinned;
        e.hidden = hidden;
        e.bytes = bytes;
        e.last_used = e.loaded_at = now;
        e_.push_back(std::move(e));
        return bit;
    }

    int size() const { return (int) e_.size(); }
    const Entry& at(int bit) const { return e_[(size_t) bit]; }
    Entry& at(int bit) { return e_[(size_t) bit]; }
    bool live(int bit) const { return bit >= 0 && bit < size() && e_[(size_t) bit].state != State::free_bit; }
    int find(const std::string& name) const {
        for (int i = 0; i < size(); ++i)
            if (e_[(size_t) i].state != State::free_bit && e_[(size_t) i].name == name) return i;
        return -1;
    }

    /// The bit a hot ADD takes (the lowest free one, or a new one past the end below kAddBits), -1 when none; `err` says why not.
    int add_bit(const std::string& name, std::string& err) const {
        if (name.empty()) { err = "an adapter needs a name"; return -1; }
        if (find(name) >= 0) { err = "the name " + name + " is in use"; return -1; }
        for (int i = 0; i < size() && i < kAddBits; ++i)
            if (e_[(size_t) i].state == State::free_bit) return i;
        if (size() < kAddBits) return size();
        err = "all " + std::to_string(kAddBits) + " adapter bits are taken (retire one first)";
        return -1;
    }
    /// The adapter in its bit, unloaded (the kernels' tables are registered: the engine says so by calling this after lora_pool_add).
    void add(int bit, const std::string& name, const std::string& file, bool runnable, bool pinned, uint64_t bytes, double now) {
        while (size() <= bit) e_.push_back(Entry{});
        Entry e;
        e.name = name;
        e.file = file;
        e.runnable = runnable;
        e.state = State::unloaded;
        e.pinned = pinned;
        e.bytes = bytes;
        e.last_used = e.loaded_at = now;
        e_[(size_t) bit] = std::move(e);
    }

    // ---- what a request may name
    /// The bits a request's `lora=` may name: loaded or not, never retiring, hidden or listed-only ones.
    uint32_t requestable() const {
        uint32_t m = 0;
        for (int i = 0; i < size(); ++i) {
            const Entry& e = e_[(size_t) i];
            if ((e.state == State::unloaded || e.state == State::loaded) && e.runnable && !e.hidden) m |= 1u << i;
        }
        return m;
    }
    uint32_t loaded() const {
        uint32_t m = 0;
        for (int i = 0; i < size(); ++i)
            if (e_[(size_t) i].state == State::loaded) m |= 1u << i;
        return m;
    }
    /// `want` (a request's mask) split: `bad` names a bit no request may name, `load` the requestable ones that are not loaded.
    struct Admit {
        uint32_t bad = 0, load = 0;
    };
    Admit admit(uint32_t want) const {
        Admit a;
        a.bad = want & ~requestable();
        a.load = want & requestable() & ~loaded();
        return a;
    }

    // ---- unloading
    /// The loaded adapter to give up first when a load lacks room: not pinned, not hidden, not in `busy` (a slot runs it) nor in
    /// `protect` (the request being admitted), the least recently used (the lowest bit on a tie); -1 when none.
    int victim(uint32_t busy, uint32_t protect) const {
        int best = -1;
        for (int i = 0; i < size(); ++i) {
            const Entry& e = e_[(size_t) i];
            if (e.state != State::loaded || e.pinned || e.hidden || (((busy | protect) >> i) & 1u)) continue;
            if (best < 0 || e.last_used < e_[(size_t) best].last_used) best = i;
        }
        return best;
    }
    /// The loaded adapters unused for `idle_s` seconds (0: never): the ones to unload at a round boundary.
    uint32_t idle(double now, double idle_s, uint32_t busy) const {
        uint32_t m = 0;
        if (idle_s <= 0) return 0;
        for (int i = 0; i < size(); ++i) {
            const Entry& e = e_[(size_t) i];
            if (e.state == State::loaded && !e.pinned && !e.hidden && !((busy >> i) & 1u) && now - e.last_used >= idle_s) m |= 1u << i;
        }
        return m;
    }
    /// A request admitted `mask`, or a slot was found running it: they are in use now.
    void touch(uint32_t mask, double now) {
        for (int i = 0; i < size(); ++i)
            if (((mask >> i) & 1u) && e_[(size_t) i].state != State::free_bit) e_[(size_t) i].last_used = now;
    }
    void note_loaded(int bit, double ms, double wait_ms, uint64_t bytes, double now) {
        Entry& e = e_[(size_t) bit];
        e.state = State::loaded;
        ++e.loads;
        e.last_load_ms = ms;
        e.wait_ms += wait_ms;
        if (bytes > 0) e.bytes = bytes;
        e.loaded_at = e.last_used = now;
    }
    void note_unloaded(int bit) {
        if (e_[(size_t) bit].state == State::loaded) e_[(size_t) bit].state = State::unloaded;
    }

    // ---- retiring
    /// No new request may name `bit`; false (with `err`) for a hidden or an unknown one.
    bool retire(int bit, std::string& err) {
        if (!live(bit)) { err = "no such adapter"; return false; }
        Entry& e = e_[(size_t) bit];
        if (e.hidden) { err = "the engine's own adapter cannot be retired"; return false; }
        if (e.state == State::retiring) return true;
        e.state = State::retiring;
        e.pinned = false;
        return true;
    }
    /// The retiring adapters no slot uses: the engine unloads them, purges their conversations and frees their bits.
    uint32_t retire_ready(uint32_t busy) const {
        uint32_t m = 0;
        for (int i = 0; i < size(); ++i)
            if (e_[(size_t) i].state == State::retiring && !((busy >> i) & 1u)) m |= 1u << i;
        return m;
    }
    /// The bit is free for a later ADD (its tables are gone and its conversations purged).
    void freed(int bit) {
        e_[(size_t) bit] = Entry{};
        while (!e_.empty() && e_.back().state == State::free_bit) e_.pop_back();
    }

    // ---- the lines
    /// INFO's `lora=`: `name:r` (requestable, also loaded or not), `name:-` (listed, not runnable or the engine's own), `name:x` (retiring),
    /// `_:x` for a free bit (so a name's place in the list stays its bit).
    std::string info() const {
        std::string s;
        for (int i = 0; i < size(); ++i) {
            const Entry& e = e_[(size_t) i];
            if (i) s += ',';
            if (e.state == State::free_bit) s += "_:x";
            else s += e.name + (e.state == State::retiring ? ":x" : (e.runnable && !e.hidden) ? ":r" : ":-");
        }
        return s;
    }
    /// The names by bit ("" for a free one) for the kernels' registry.
    std::vector<std::string> names() const {
        std::vector<std::string> n;
        for (const Entry& e : e_) n.push_back(e.state == State::free_bit ? std::string() : e.name);
        return n;
    }
    static const char* state_name(State s) {
        switch (s) {
            case State::loaded: return "loaded";
            case State::unloaded: return "unloaded";
            case State::retiring: return "retiring";
            default: return "free";
        }
    }
    /// One adapter's `LORA` JSON object (no newline); `dev_bytes`: its tables per device, "0:12345,1:678" style done by the caller.
    std::string json(int bit, double now, const std::string& devs) const {
        const Entry& e = e_[(size_t) bit];
        char num[160];
        std::string s = "{\"name\":\"" + esc(e.name) + "\",\"bit\":" + std::to_string(bit) + ",\"state\":\"" + state_name(e.state) +
                        "\",\"pinned\":" + (e.pinned ? "true" : "false") + ",\"hidden\":" + (e.hidden ? "true" : "false") +
                        ",\"runnable\":" + (e.runnable ? "true" : "false") + ",\"bytes\":" + std::to_string(e.bytes);
        std::snprintf(num, sizeof num, ",\"idle_s\":%.1f,\"loads\":%u,\"last_load_ms\":%.1f,\"wait_ms\":%.1f,\"modules\":%d",
                      std::max(0.0, now - e.last_used), e.loads, e.last_load_ms, e.wait_ms, e.modules);
        s += num;
        s += ",\"devices\":\"" + esc(devs) + "\",\"kinds\":\"" + esc(e.kinds) + "\"}";
        return s;
    }
    static std::string esc(const std::string& t) {
        std::string o;
        for (char c : t) {
            if (c == '"' || c == '\\') o += '\\';
            if ((unsigned char) c >= 0x20) o += c;
        }
        return o;
    }

private:
    std::vector<Entry> e_;
};

}  // namespace basalt::models::qwen4exp::serve
