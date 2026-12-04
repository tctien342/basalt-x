// A shed-on-pressure spool. Inference never waits for a log file, the writer, or NFS.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace basalt::models::qwen4exp::serve {

class TunerTrace {
public:
    static TunerTrace* instance() {
        static TunerTrace* trace = []() -> TunerTrace* {
            const char* directory = std::getenv("BASALT_TUNER_TRACE_DIR");
            const char* tag = std::getenv("BASALT_TUNER_TRACE_TAG");
            if (!directory || !directory[0] || !tag || std::string_view(tag).size() != 64 ||
                std::string_view(tag).find_first_not_of("0123456789abcdef") != std::string_view::npos)
                return nullptr;
            try {
                return new TunerTrace(directory, tag);
            } catch (...) {
                return nullptr;
            }
        }();
        return trace;
    }

    uint64_t request() { return ++requests_; }

    template<class... Args>
    void record(uint64_t request, unsigned part, const char* event, const char* format, Args... args) {
        using namespace std::chrono;
        const auto seq = ++events_; // Gaps disclose records shed at the producer.
        Line line{};
        const int header_size = std::snprintf(line.text.data(), line.text.size(),
                                 "basalt tuner: v=1 tag=%s run=%lld seq=%llu us=%lld req=%llu part=%u event=%s ",
                                 tag_.c_str(), (long long)run_, (unsigned long long)seq,
                                 (long long)duration_cast<microseconds>(steady_clock::now().time_since_epoch()).count(),
                                 (unsigned long long)request, part, event);
        if (header_size < 0 || (size_t)header_size >= line.text.size()) return;
        const int size = std::snprintf(line.text.data() + header_size, line.text.size() - header_size, format, args...);
        if (size < 0 || (size_t)(header_size + size) + 1 >= line.text.size()) return;
        line.size = header_size + size + 1;
        line.text[line.size - 1] = '\n';
        auto head = head_.load(std::memory_order_relaxed);
        if (head - tail_.load(std::memory_order_acquire) >= queue_.size() ||
            !head_.compare_exchange_strong(head, head + 1, std::memory_order_relaxed))
            return;
        auto& entry = queue_[head % queue_.size()];
        entry.line = line;
        entry.ready.store(true, std::memory_order_release);
    }

private:
    struct Line {
        std::array<char, 768> text;
        size_t size;
    };
    const std::filesystem::path directory_;
    const std::string tag_;
    const int64_t run_ = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    std::atomic<uint64_t> requests_{0}, events_{0};
    struct Entry {
        Line line;
        std::atomic<bool> ready{false};
    };
    static_assert(std::atomic<uint64_t>::is_always_lock_free && std::atomic<bool>::is_always_lock_free);
    std::array<Entry, 2048> queue_;
    std::atomic<uint64_t> head_{0}, tail_{0};

    TunerTrace(const char* directory, const char* tag) : directory_(directory), tag_(tag) {
        // The worker is process-owned. Its shutdown path never joins a stalled storage operation.
        std::thread([this] { write_loop(); }).detach();
    }

    std::FILE* open_segment(unsigned ordinal) {
        namespace fs = std::filesystem;
        std::vector<fs::path> old;
        for (const auto& entry : fs::directory_iterator(directory_)) {
            const auto name = entry.path().filename().string();
            if (name.size() == 41 && name.starts_with("tuner-") && name.ends_with(".log") &&
                name[26] == '-' &&
                name.substr(6, 20).find_first_not_of("0123456789") == std::string::npos &&
                name.substr(27, 10).find_first_not_of("0123456789") == std::string::npos &&
                fs::is_regular_file(entry.symlink_status()))
                old.push_back(entry.path());
        }
        std::sort(old.begin(), old.end());
        for (size_t i = 0; i + 8 <= old.size(); ++i)
            if (!fs::remove(old[i])) return nullptr;
        char name[48];
        std::snprintf(name, sizeof(name), "tuner-%020lld-%010u.log", (long long)run_, ordinal);
        return std::fopen((directory_ / name).string().c_str(), "wx");
    }

    void write_loop() {
        constexpr size_t segment_limit = 32 * (1 << 20);
        std::array<Line, 32> batch;
        std::FILE* file = nullptr;
        unsigned ordinal = 0;
        size_t used = 0;
        while (true) {
            size_t count = 0;
            auto tail = tail_.load(std::memory_order_relaxed);
            while (count < batch.size()) {
                auto& entry = queue_[tail % queue_.size()];
                if (!entry.ready.load(std::memory_order_acquire)) break;
                batch[count++] = entry.line;
                entry.ready.store(false, std::memory_order_relaxed);
                tail_.store(++tail, std::memory_order_release);
            }
            if (count == 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
                continue;
            }
            try {
                for (size_t i = 0; i < count; ++i) {
                    if (file && used + batch[i].size > segment_limit) {
                        std::fclose(file);
                        file = nullptr;
                    }
                    if (!file) {
                        used = 0;
                        file = open_segment(++ordinal);
                    }
                    if (!file || std::fwrite(batch[i].text.data(), 1, batch[i].size, file) != batch[i].size)
                        break;
                    used += batch[i].size;
                }
                if (file && std::fflush(file) == 0 && !std::ferror(file)) continue;
            } catch (...) {
                // An unavailable spool sheds observations instead of affecting the inference worker.
            }
            if (file) std::fclose(file);
            file = nullptr;
            std::this_thread::sleep_for(std::chrono::milliseconds(250));
        }
    }
};

inline uint64_t next_tuner_request() {
    auto* trace = TunerTrace::instance();
    return trace ? trace->request() : 0;
}

template<class... Args>
void tuner_trace(uint64_t request, unsigned part, const char* event, const char* format, Args... args) {
    if (request) TunerTrace::instance()->record(request, part, event, format, args...);
}

struct TunerAttemptTrace {
    uint64_t request;
    unsigned part;
    bool pending = false;

    void end(const char* reason, int state) {
        if (pending) tuner_trace(request, part, "trial_end", "reason=%s state=%d", reason, state);
        pending = false;
    }
    ~TunerAttemptTrace() { end("part_censored", -1); }
};

} // namespace basalt::models::qwen4exp::serve
