// A STOP that arrived before an EMB command is not the command's: the flag reads clear during it and comes back after it;
// a STOP during the command stays (host only).
#include "embed_stop.hpp"

#include <cassert>
#include <iostream>

using basalt::program::serve::EmbedStopScope;

int main() {
    std::atomic<bool> stop{true};    // an early-ended reply left its STOP behind
    {
        EmbedStopScope scope(stop);
        assert(!stop.load());        // the embedding is not halted by it
    }
    assert(stop.load());             // a request that is still running keeps its STOP

    stop.store(false);
    {
        EmbedStopScope scope(stop);
        assert(!stop.load());
        stop.store(true);            // a STOP during the command
        assert(stop.load());         // halts it
    }
    assert(stop.load());

    stop.store(false);
    {
        EmbedStopScope scope(stop);
    }
    assert(!stop.load());            // nothing pending stays nothing
    std::cout << "embed_stop_test ok\n";
    return 0;
}
