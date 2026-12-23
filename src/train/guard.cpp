// src/train/guard.cpp - the watch over a training process that stands still (bt_guard, bt_beat in experts.h).
#include "experts.h"

#include <dirent.h>
#include <execinfo.h>
#include <fcntl.h>
#include <signal.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr int kStarts = 3;                         // stands still this often: the run ends
constexpr const char* kCount = "BASALT_TRAIN_STALLS";
std::atomic<int64_t> beat_ms{0};                   // of the last sign of life, 0: nothing runs
std::atomic<int> printing{0}, printed{0};

int64_t now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

void print_stack(int) {
    while (printing.exchange(1)) usleep(200);
    void* at[48];
    char head[64];
    const int n = backtrace(at, 48), m = std::snprintf(head, sizeof head, "\nthread %ld\n", (long) syscall(SYS_gettid));
    if (write(2, head, (size_t) m) == m) backtrace_symbols_fd(at, n, 2);
    ++printed;
    printing = 0;
}

template <class F>
void each_number(const char* folder, F&& f) {
    DIR* d = opendir(folder);
    if (d == nullptr) return;
    std::vector<int> all;
    while (const dirent* e = readdir(d))
        if (e->d_name[0] != '.') all.push_back(std::atoi(e->d_name));
    closedir(d);
    for (int i : all) f(i);
}

void stands_still(double seconds) {
    const char* was = std::getenv(kCount);
    const int count = 1 + (was != nullptr ? std::atoi(was) : 0);
    std::fprintf(stderr, "a layer has not ended in %.0f s: the stacks of every thread\n", seconds);
    std::fflush(stderr);
    struct sigaction own {};
    if (sigaction(SIGUSR1, nullptr, &own) == 0 && own.sa_handler != SIG_DFL && own.sa_handler != SIG_IGN) raise(SIGUSR1);
    struct sigaction sa {};
    sa.sa_handler = print_stack;
    sigaction(SIGUSR2, &sa, nullptr);
    int sent = 0;
    each_number("/proc/self/task", [&](int tid) {
        if (tid != (int) syscall(SYS_gettid) && syscall(SYS_tgkill, getpid(), tid, SIGUSR2) == 0) ++sent;
    });
    for (int i = 0; i < 50 && printed < sent; ++i) usleep(100000);
    if (count >= kStarts) {
        std::fprintf(stderr, "the run stood still %d times: it ends here, its last checkpoint stays\n", count);
        _exit(1);
    }
    std::ifstream f("/proc/self/cmdline", std::ios::binary);
    std::string line((std::istreambuf_iterator<char>(f)), {});
    std::vector<char*> argv;
    for (size_t a = 0; a < line.size(); a += std::strlen(line.c_str() + a) + 1) argv.push_back(line.data() + a);
    argv.push_back(nullptr);
    setenv(kCount, std::to_string(count).c_str(), 1);
    each_number("/proc/self/fd", [](int fd) { if (fd > 2) fcntl(fd, F_SETFD, FD_CLOEXEC); });   // the cards are free with their files
    std::fprintf(stderr, "starting again from the last checkpoint (%d of %d)\n", count, kStarts - 1);
    execvp(argv[0], argv.data());
    std::perror("cannot start again");
    _exit(1);
}

}  // namespace

extern "C" {

void bt_guard(double seconds) {
    static std::atomic<bool> on{false};
    if (on.exchange(true)) return;
    void* warm[2];
    backtrace(warm, 2);   // its first call loads a library, which a stopped thread might not get to do
    std::thread([seconds] {
        for (;;) {
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
            const int64_t at = beat_ms;
            if (at != 0 && (double) (now_ms() - at) > seconds * 1000) stands_still(seconds);
        }
    }).detach();
}

void bt_beat(int running) { beat_ms = running ? now_ms() : 0; }

}  // extern "C"
