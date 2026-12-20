// tests/models/qwen4exp/lora_pool_test.cpp - the LoRA pool's host decisions (serve/lora_pool.hpp): bit allocation, retire and reuse,
// LRU choice, idle policy, admission split, the INFO and LORA lines.  No GPU.
#include "serve/lora_pool.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

using basalt::models::qwen4exp::serve::LoraPool;

static int g_fail = 0;
#define CHECK(c)                                                                  \
    do {                                                                          \
        if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++g_fail; } \
    } while (0)

static LoraPool start() {   // bits 0..3: a pinned+loaded, b unloaded, c loaded, hidden loop adapter loaded+pinned
    LoraPool p;
    p.adopt("a", "a.bin", true, true, true, false, 100, 0);
    p.adopt("b", "b.bin", true, false, false, false, 200, 0);
    p.adopt("c", "c.bin", true, true, false, false, 300, 0);
    p.adopt("loop-coda", "l.bin", true, true, true, true, 50, 0);
    return p;
}

int main() {
    LoraPool p = start();
    CHECK(p.requestable() == 0x7u);          // a b c; the hidden one is not
    CHECK(p.loaded() == 0xDu);               // a c loop
    LoraPool::Admit a = p.admit(0x3);        // a (loaded) + b (not)
    CHECK(a.load == 0x2u && a.bad == 0);
    a = p.admit(0x8);                        // the hidden bit
    CHECK(a.bad == 0x8u);
    a = p.admit(0x10);                       // unknown bit
    CHECK(a.bad == 0x10u);
    CHECK(p.info() == "a:r,b:r,c:r,loop-coda:-");

    // LRU: c is the only unpinned loaded one; after b loads, the older of b and c goes first
    p.touch(0x4, 10);
    p.note_loaded(1, 12.5, 12.5, 200, 20);
    CHECK(p.loaded() == 0xFu);
    CHECK(p.victim(0, 0) == 2);              // c last used at 10, b at 20
    CHECK(p.victim(0x4, 0) == 1);            // c busy -> b
    CHECK(p.victim(0x4, 0x2) == -1);         // both protected / busy: none (a pinned, loop hidden)
    p.touch(0x4, 30);
    CHECK(p.victim(0, 0) == 1);
    CHECK(p.victim(0, 0x2) == 2);

    // idle policy
    CHECK(p.idle(100, 600, 0) == 0);         // nothing idle 600 s
    CHECK(p.idle(700, 600, 0) == 0x6u);      // b (last 20) idle 680 s, c (30) idle 670 s
    CHECK(p.idle(629, 600, 0) == 0x2u);      // only b: 609 s vs c 599 s
    CHECK(p.idle(700, 0, 0) == 0);           // idle_s 0: never
    CHECK(p.idle(700, 600, 0x2) == 0x4u);    // a busy bit is not idle
    p.note_unloaded(1);
    CHECK(p.at(1).state == LoraPool::State::unloaded && p.at(1).loads == 1);
    CHECK(p.admit(0x2).load == 0x2u);

    // retire: no new request, the bit frees when no slot uses it, then ADD reuses it
    std::string err;
    CHECK(!p.retire(3, err));                // hidden
    CHECK(p.retire(1, err));
    CHECK((p.requestable() & 0x2u) == 0);
    CHECK(p.admit(0x2).bad == 0x2u);
    CHECK(p.info() == "a:r,b:x,c:r,loop-coda:-");
    CHECK(p.retire_ready(0x2) == 0 && p.retire_ready(0) == 0x2u);
    p.freed(1);
    CHECK(!p.live(1) && p.info() == "a:r,_:x,c:r,loop-coda:-");
    CHECK(p.find("b") < 0);
    CHECK(p.add_bit("b2", err) == 1);        // the lowest free bit, reused
    CHECK(p.add_bit("a", err) == -1 && !err.empty());   // a name in use
    p.add(1, "b2", "b2.bin", true, false, 10, 40);
    CHECK(p.at(1).state == LoraPool::State::unloaded && p.at(1).name == "b2");
    CHECK(p.add_bit("d", err) == 4);         // past the end
    // the last bits free: the table shrinks, a later ADD takes the end again
    p.freed(3);
    CHECK(p.size() == 3);
    p.add(3, "loop-coda", "x", true, true, 1, 0);
    // the cap
    LoraPool q;
    for (int i = 0; i < LoraPool::kAddBits; ++i) q.adopt("n" + std::to_string(i), "f", true, false, false, false, 1, 0);
    CHECK(q.add_bit("z", err) == -1);
    CHECK(q.retire(7, err));
    q.freed(7);
    CHECK(q.add_bit("z", err) == 7);
    CHECK(q.names()[7].empty());

    // a listed (not runnable) adapter is never requestable or loadable
    LoraPool r;
    r.adopt("x", "f", false, false, false, false, 0, 0);
    CHECK(r.requestable() == 0 && r.admit(1).bad == 1 && r.info() == "x:-");

    const std::string j = start().json(0, 5, "0:100");
    CHECK(j.find("\"name\":\"a\"") != std::string::npos && j.find("\"state\":\"loaded\"") != std::string::npos &&
          j.find("\"pinned\":true") != std::string::npos);
    std::printf(g_fail ? "lora_pool_test: %d FAILED\n" : "lora_pool_test: ok\n", g_fail);
    return g_fail ? 1 : 0;
}
