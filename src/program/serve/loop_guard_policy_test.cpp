#include "loop_guard_policy.hpp"

#include <cassert>
#include <iostream>

using Guard = basalt::serve::loop_guard::Policy;

int main() {
    Guard thinking(2, true, 9, 10);
    for (int i = 0; i < 63; ++i) assert(thinking.committed(3, "loop", true) == Guard::None);
    assert(thinking.committed(3, "loop", true) == Guard::Nudge);
    assert(thinking.suppress_drafts() && thinking.level == 1 && thinking.bias_id() == 3 && thinking.bias() < 0);
    assert(thinking.committed(3, "loop", true) == Guard::None);
    assert(thinking.committed(3, "loop", true) == Guard::Close);
    assert(thinking.events == 1 && thinking.level == 4);

    Guard recovered(2, true, 9, 10);
    for (int i = 0; i < 64; ++i) recovered.committed(3, "loop", true);
    assert(recovered.committed(4, "different", true) == Guard::None);
    assert(!recovered.suppress_drafts() && recovered.bias_id() == -1);

    Guard observe(1, true, 9, 10);
    for (int i = 0; i < 63; ++i) observe.committed(3, "loop", true);
    assert(observe.committed(3, "loop", true) == Guard::Observed);
    for (int i = 0; i < 256; ++i) assert(observe.committed(3, "loop", true) == Guard::None);
    assert(!observe.suppress_drafts() && observe.bias_id() == -1 && observe.events == 1);

    Guard after_close(2, true, 9, 10);
    for (int i = 0; i < 60; ++i) after_close.committed(3, "loop", true);
    assert(after_close.committed(9, "", true) == Guard::None);
    for (int i = 0; i < 63; ++i) assert(after_close.committed(3, "loop", true) == Guard::None);
    assert(after_close.committed(3, "loop", true) == Guard::Terminate);

    Guard tool(2, false, 9, 10);
    assert(tool.committed(10, "", true) == Guard::None);
    for (int i = 0; i < 256; ++i) assert(tool.committed(3, "loop", true) == Guard::None);
    assert(tool.events == 0);
    std::cout << "Loop guard policy: 5 fixture groups passed\n";
}
