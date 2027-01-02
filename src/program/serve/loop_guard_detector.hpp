#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace basalt::serve::loop_guard {

struct Hit {
    int period;  // Width of the last repetition, in raw tokens.
    int tokens;  // Raw token span from the first occurrence to the current token.
    int next_id; // First raw ID in the last repetition; -1 if not token-aligned.
    std::size_t start = 0; // Raw offset since clear(), including fenced tokens.
};

namespace detail {

inline constexpr std::size_t cycle_window = 4096;

// Consume one UTF-8 character. Isolate malformed bytes instead of swallowing
// a following ASCII delimiter.
inline char32_t take_char(std::string_view& bytes) {
    const auto first = static_cast<unsigned char>(bytes.front());
    bytes.remove_prefix(1);
    if (first < 0x80) return first;
    const unsigned more = first < 0xc2 ? 0 : first < 0xe0 ? 1 : first < 0xf0 ? 2 : first < 0xf5 ? 3 : 0;
    if (more == 0 || bytes.size() < more) return 0xfffd;
    char32_t code = first & (0x7f >> (more + 1));
    for (unsigned i = 0; i < more; ++i) {
        const auto next = static_cast<unsigned char>(bytes[i]);
        if ((next & 0xc0) != 0x80) return 0xfffd;
        code = (code << 6) | (next & 0x3f);
    }
    if ((more == 2 && code < 0x800) || (more == 3 && code < 0x10000) ||
        (code >= 0xd800 && code <= 0xdfff) || code > 0x10ffff) return 0xfffd;
    bytes.remove_prefix(more);
    return code;
}

inline bool space(char32_t c) {
    return c == ' ' || (c >= '\t' && c <= '\r') || c == 0x85 || c == 0xa0 || c == 0x1680 ||
           (c >= 0x2000 && c <= 0x200a) || c == 0x2028 || c == 0x2029 || c == 0x202f ||
           c == 0x205f || c == 0x3000;
}

inline bool digit(char32_t c) {
    return (c >= '0' && c <= '9') || (c >= 0xff10 && c <= 0xff19);
}

// Only line-start Markdown fences qualify. Keep partial delimiters across
// tokens; a token intersecting either delimiter or the block is exempt whole.
class Fence {
public:
    bool push(std::string_view piece) {
        bool masked = width_ != 0;
        for (const char c : piece) {
            if (c == '\n' || c == '\r') {
                if (!invalid_ && run_ >= 3) {
                    if (width_ == 0) {
                        width_ = run_;
                        marker_ = line_marker_;
                        masked = true;
                    } else if (line_marker_ == marker_ && run_ >= width_) {
                        width_ = 0;
                    }
                }
                indent_ = run_ = 0;
                invalid_ = trailer_ = false;
            } else if (!invalid_) {
                if (run_ == 0) {
                    if (c == ' ' && indent_ < 3) ++indent_;
                    else if (c == '`' || c == '~') {
                        line_marker_ = c;
                        run_ = 1;
                    } else invalid_ = true;
                } else if (!trailer_ && c == line_marker_) {
                    ++run_;
                } else {
                    trailer_ = true;
                    invalid_ = run_ < 3 || (width_ != 0 ? c != ' ' && c != '\t'
                                                         : line_marker_ == '`' && c == '`');
                }
            }
        }
        return masked;
    }

private:
    std::size_t width_ = 0, run_ = 0;
    int indent_ = 0;
    char marker_ = 0, line_marker_ = 0;
    bool invalid_ = false, trailer_ = false;
};

class Cycle {
public:
    void clear() { count_ = last_content_ = 0; }

    std::optional<Hit> push(std::size_t end, std::int32_t id, std::string_view piece, bool allow_counters) {
        const auto atom = classify(id, piece);
        const auto head = end > cycle_window ? end - cycle_window : 0;
        if (atom == white && count_ != 0 && symbol(count_).atom == white) {
            // The normalized tail has not changed; only its raw width has.
            const auto raw = end - std::max(head, symbol(count_).at);
            if (raw >= 64) return Hit{1, static_cast<int>(raw), id};
            return read(end, head, allow_counters);
        }

        ++count_;
        if (atom != white && atom != number && !counter_piece(piece)) last_content_ = count_;
        const bool numeric = atom == number || (!allow_counters && contains_digit(piece));
        symbols_[(count_ - 1) % cycle_window] = {atom, end - 1, id, numeric};
        const auto limit = std::min(max_period, count_ - 1);
        if (limit == 0) return std::nullopt;
        if (phases_.empty()) {
            periods_.resize(max_period);
            phases_.resize(max_period * (max_period + 1) / 2);
        }
        std::optional<Hit> hit;
        for (std::size_t p = 1; p <= limit; ++p) {
            auto& state = periods_[p - 1];
            if (count_ == p + 1) state.reset();
            const auto& prior = symbol(count_ - p);
            const bool normalized_match = atom == prior.atom;
            const bool raw_match = normalized_match && (atom == white || id == prior.id);
            if (!raw_match) {
                state.last_raw_miss = count_;
                if (numeric || prior.numeric) state.last_numeric_miss = count_;
            }
            // Whitespace stays collapsed at every period.
            const auto suffix = state.update(count_, p, !(p < long_period ? raw_match : normalized_match));
            auto& phase = phases_[p * (p - 1) / 2 + state.phase];
            // The same phase was last visited exactly one period ago. A good
            // block extends its preceding aligned span, not a straddling one.
            std::size_t span = 0;
            if (suffix >= p) {
                if (count_ >= 3 * p && phase.span != 0) {
                    span = std::min<std::size_t>(phase.span + p, cycle_window);
                } else {
                    span = 2 * p + (count_ > 2 * p ? phase.suffix : 0);
                }
            }
            phase = {static_cast<std::uint16_t>(span), static_cast<std::uint16_t>(std::min(suffix, p - 1))};
            if (++state.phase == p) state.phase = 0;
            if (!hit) hit = confirm(p, span, state, end, head, allow_counters);
        }
        return hit;
    }

private:
    static constexpr std::size_t long_period = 8, max_period = 512;
    static constexpr std::int64_t white = INT64_C(1) << 32;
    static constexpr std::int64_t number = white + 1;

    struct Symbol {
        std::int64_t atom;
        std::size_t at;
        std::int32_t id;
        bool numeric;
    };
    struct Phase {
        std::uint16_t span = 0, suffix = 0;
    };
    struct Period {
        std::array<std::size_t, max_period / 10 + 1> misses;
        std::size_t phase = 0, used = 0, cursor = 0, last_raw_miss = 0, last_numeric_miss = 0;

        void reset() { phase = used = cursor = last_raw_miss = last_numeric_miss = 0; }

        std::size_t update(std::size_t count, std::size_t p, bool miss) {
            const auto capacity = p / 10 + 1;
            // The (budget+1)th most recent miss limits the good suffix.
            if (miss) {
                misses[cursor] = count;
                if (++cursor == capacity) cursor = 0;
                if (used < capacity) ++used;
            }
            return used == capacity ? count - misses[cursor] : count - p;
        }
    };

    static std::int64_t classify(std::int32_t id, std::string_view piece) {
        if (piece.empty()) return id;
        char32_t c;
        do {
            c = take_char(piece);
            if (!space(c)) break;
            if (piece.empty()) return white;
        } while (true);
        if (!digit(c)) return id;
        // Trim whitespace around a numeric piece, not within it.
        while (!piece.empty()) {
            c = take_char(piece);
            if (digit(c)) continue;
            if (!space(c)) return id;
            while (!piece.empty()) if (!space(take_char(piece))) return id;
        }
        return number;
    }

    static bool contains_digit(std::string_view piece) {
        while (!piece.empty()) if (digit(take_char(piece))) return true;
        return false;
    }

    static bool counter_piece(std::string_view piece) {
        if (piece.empty()) return false;
        while (!piece.empty()) {
            const auto c = take_char(piece);
            if (c != ',' && !digit(c) && !space(c)) return false;
        }
        return true;
    }

    const Symbol& symbol(std::size_t n) const { return symbols_[(n - 1) % cycle_window]; }

    // With digit normalization a template can look periodic even as it emits new records. Check only
    // confirmed candidates: keep raw near-cycles and tolerate a single changing numeric field in prose.
    bool progressing_fields(std::size_t p) const {
        std::size_t raw_ab = 0, raw_bc = 0;
        int fields = 0;
        bool in_number = false, complete = false, ab = false, bc = false, ac = false;
        for (std::size_t i = 0; i < p; ++i) {
            const auto& a = symbol(count_ - 3 * p + i + 1);
            const auto& b = symbol(count_ - 2 * p + i + 1);
            const auto& c = symbol(count_ - p + i + 1);
            const bool diff_ab = a.id != b.id && !(a.atom == white && b.atom == white);
            const bool diff_bc = b.id != c.id && !(b.atom == white && c.atom == white);
            raw_ab += diff_ab;
            raw_bc += diff_bc;
            if (a.atom == number && b.atom == number && c.atom == number) {
                if (!in_number) {
                    // Skip runs touching either block edge: rotation can split one field into two.
                    complete = i != 0;
                    ab = bc = ac = false;
                    in_number = true;
                }
                ab |= diff_ab;
                bc |= diff_bc;
                ac |= a.id != c.id;
            } else if (in_number) {
                fields += complete && ab && bc && ac;
                in_number = false;
            }
        }
        return fields >= 2 && raw_ab > p / 10 && raw_bc > p / 10;
    }

    std::optional<Hit> confirm(std::size_t p, std::size_t span, const Period& state,
                               std::size_t end, std::size_t head, bool allow_counters) const {
        if (span < 3 * p || symbol(count_ - 3 * p + 1).at < head) return std::nullopt;
        // An answer stop should have evidence beyond a recurring numeric template. Start after the
        // last digit-bearing token mismatch and qualify the remaining suffix on its own.
        if (!allow_counters) span = std::min(span, p + count_ - state.last_numeric_miss);
        // A digit/separator-only block has no content to corroborate a long normalized match.
        if (p >= long_period && last_content_ <= count_ - p) span = std::min(span, p + count_ - state.last_raw_miss);
        if (span < 3 * p) return std::nullopt;
        const auto raw = end - std::max(head, symbol(count_ - span + 1).at);
        if (raw < (p < long_period ? 64 : std::max<std::size_t>(96, 3 * p))) return std::nullopt;
        if (allow_counters && p >= long_period && state.last_raw_miss > count_ - 2 * p && progressing_fields(p))
            return std::nullopt;
        const auto& last = symbol(count_ - p + 1);
        return Hit{static_cast<int>(end - last.at), static_cast<int>(raw), last.id};
    }

    std::optional<Hit> read(std::size_t end, std::size_t head, bool allow_counters) const {
        for (std::size_t p = 1; p <= std::min(max_period, count_ / 3); ++p) {
            const auto& state = periods_[p - 1];
            const auto last = state.phase == 0 ? p - 1 : state.phase - 1;
            const auto span = phases_[p * (p - 1) / 2 + last].span;
            if (auto hit = confirm(p, span, state, end, head, allow_counters)) return hit;
        }
        return std::nullopt;
    }

    std::array<Symbol, cycle_window> symbols_{};
    std::vector<Period> periods_;
    std::vector<Phase> phases_;
    std::size_t count_ = 0, last_content_ = 0;
};

// Where the detector above is off (code, a call's arguments) only a repeat token for token counts: records, tables and
// lists repeat legitimately. One of a period up to `longest`.
class ShortRepeat {
public:
    static constexpr int longest = 16;

    void clear() {
        if (count_ != 0) *this = {};
    }

    // The shortest period that fills the last `least` tokens or more, 0: none.
    int push(std::int32_t id, int least) {
        const int n = count_++;
        int hit = 0;
        for (int p = 1; p <= longest; ++p) {
            run_[p] = n >= p && ids_[(n - p) % longest] == id ? run_[p] + 1 : 0;
            if (hit == 0 && run_[p] + p >= least) hit = p;
        }
        ids_[n % longest] = id;
        return hit;
    }

    int tokens(int period) const { return run_[period] + period; }

private:
    std::array<std::int32_t, longest> ids_{};
    std::array<int, longest + 1> run_{};    // [p]: the last ids in a row that equal the id p before them
    int count_ = 0;
};

// A block of up to `Longest` tokens (a power of two) written again and again. Follows one period at a time: the distance to
// the last place of the newest `seed` ids. A repeat inside the block can only mislead it until that breaks off.
template <int Longest>
class BlockRepeat {
public:
    static constexpr int longest = Longest;

    void clear() {
        if (count_ != 0) *this = {};
    }

    // The period, once it fills `least` tokens and stands there `times` times; else 0.
    int push(std::int32_t id, int least, int times) {
        const bool on = period_ != 0 && ids_[(count_ - period_) % ring] == id;
        ids_[count_++ % ring] = id;
        run_ = on ? run_ + 1 : 0;
        if (count_ < seed) return 0;
        std::uint32_t key = 0;
        for (unsigned i = 1; i <= seed; ++i) key = (key ^ static_cast<std::uint32_t>(ids_[(count_ - i) % ring])) * 0x9e3779b1u;
        auto& place = places_[key >> (std::countl_zero(ring) + 1)];
        if (!on) period_ = place != 0 && count_ - place <= longest ? count_ - place : 0;
        place = count_;
        return period_ != 0 && tokens() >= std::max(least, times * static_cast<int>(period_)) ? static_cast<int>(period_) : 0;
    }

    int tokens() const { return static_cast<int>(run_ + period_); }

private:
    static constexpr unsigned ring = 2 * Longest, seed = 8;
    std::array<std::int32_t, ring> ids_{};
    std::array<unsigned, ring> places_{};   // by the hash of `seed` ids: the count when they last ended here
    unsigned count_ = 0, period_ = 0, run_ = 0;
};

class Sentence {
public:
    Sentence() = default;
    Sentence(const Sentence&) = delete; // order_ holds stable iterators into units_.
    Sentence& operator=(const Sentence&) = delete;
    Sentence(Sentence&&) = default;
    Sentence& operator=(Sentence&&) = default;

    void clear() {
        order_.clear();
        units_.clear();
        reset_unit();
    }

    std::optional<Hit> push(std::size_t at, std::int32_t id, std::string_view piece, bool allow_counters) {
        const auto end = at + 1;
        const auto head = end > window ? end - window : 0;
        while (!order_.empty() && order_.front()->second.spans.front().start < head) expire();

        std::optional<Hit> hit;
        bool clean_start = true;
        while (!piece.empty()) {
            const auto bytes = piece;
            const auto c = take_char(piece);
            if (c == '.' || c == '!' || c == '?' || c == '\n' || c == '\r' || c == 0x3002 ||
                c == 0xff01 || c == 0xff1f || c == 0x2028 || c == 0x2029) {
                if (length_ >= 24 && unit_.size() <= max_bytes && start_ >= head) {
                    auto found = record(start_, end, head, next_id_);
                    if (found) {
                        for (auto rest = piece; !rest.empty();) {
                            if (!space(take_char(rest))) {
                                found->next_id = -1;
                                break;
                            }
                        }
                        hit = found;
                    }
                }
                reset_unit();
                clean_start = false;
            } else if (space(c)) {
                pending_space_ = length_ != 0;
                in_digits_ = false;
            } else if (unit_.size() <= max_bytes) {
                if (length_ == 0) {
                    start_ = at;
                    next_id_ = clean_start ? id : -1;
                }
                if (pending_space_) {
                    unit_.push_back(' ');
                    ++length_;
                    pending_space_ = false;
                }
                if (allow_counters && digit(c)) {
                    if (!in_digits_) {
                        unit_.push_back('0');
                        ++length_;
                    }
                    in_digits_ = true;
                } else {
                    if (c >= 'A' && c <= 'Z') unit_.push_back(static_cast<char>(c + ('a' - 'A')));
                    else unit_.append(bytes.substr(0, bytes.size() - piece.size()));
                    ++length_;
                    in_digits_ = false;
                }
                clean_start = false;
            }
        }
        return hit;
    }

private:
    static constexpr std::size_t window = 1024, max_bytes = 8192;
    struct Span { std::size_t start, end; };
    struct Occurrences {
        std::deque<Span> spans;
        std::size_t covered = 0;
    };
    using Units = std::map<std::string, Occurrences>;

    void reset_unit() {
        unit_.clear();
        length_ = 0;
        pending_space_ = in_digits_ = false;
    }

    void expire() {
        const auto key = order_.front();
        order_.pop_front();
        auto& entries = key->second;
        const auto span = entries.spans.front();
        entries.spans.pop_front();
        const auto until = entries.spans.empty() ? span.end : std::min(span.end, entries.spans.front().start);
        entries.covered -= until - span.start;
        if (entries.spans.empty()) units_.erase(key);
    }

    std::optional<Hit> record(std::size_t start, std::size_t end, std::size_t head, int id) {
        if (order_.size() == window) expire();
        const auto key = units_.try_emplace(unit_).first;
        auto& entries = key->second;
        const auto from = entries.spans.empty() ? start : std::max(start, entries.spans.back().end);
        entries.covered += end - from;
        entries.spans.push_back({start, end});
        order_.push_back(key);
        if (entries.spans.size() < 4 || entries.covered * 10 < (end - head) * 3) return std::nullopt;
        return Hit{static_cast<int>(end - start), static_cast<int>(end - entries.spans.front().start), id};
    }

    std::string unit_;
    std::size_t start_ = 0, length_ = 0;
    int next_id_ = -1;
    bool pending_space_ = false, in_digits_ = false;
    Units units_;
    std::deque<Units::iterator> order_;
};

} // namespace detail

// One detector per output stream. Feed committed IDs and finished piece bytes
// only. Clear at request/phase boundaries; grammar and repeat_ok are caller policy.
class Detector {
public:
    std::optional<Hit> push(std::int32_t id, std::string_view piece, bool allow_counters = true) {
        ++end_;
        fenced_ = fence_.push(piece);
        if (fenced_) {
            if (at_ != 0) clear_history();
            return std::nullopt;
        }
        auto cycle = cycle_.push(at_ + 1, id, piece, allow_counters);
        auto sentence = sentence_.push(at_++, id, piece, allow_counters);
        auto hit = cycle ? cycle : sentence;
        if (hit) hit->start = end_ - static_cast<std::size_t>(hit->tokens);
        return hit;
    }

    void clear() {
        fence_ = {};
        fenced_ = false;
        end_ = 0;
        clear_history();
    }

    bool fenced() const { return fenced_; } // The last token was part of a code block, which this detector skips.

private:
    void clear_history() {
        cycle_.clear();
        sentence_.clear();
        at_ = 0;
    }

    std::size_t at_ = 0, end_ = 0;
    bool fenced_ = false;
    detail::Fence fence_;
    detail::Cycle cycle_;
    detail::Sentence sentence_;
};

} // namespace basalt::serve::loop_guard
