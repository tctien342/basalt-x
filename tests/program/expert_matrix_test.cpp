// The expert matrix's pure parts: the console's card numbers, the use window and the `EXPERTS` line.
#include "expert_matrix_line.hpp"

#include <cstdio>
#include <string>
#include <vector>

using namespace basalt::core;
using basalt::program::serve::expert_matrix_json;

static int failures = 0;

#define CHECK(x) do { if (!(x)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failures; } } while (0)

int main() {
    {   // the console's Card 0 is the lower PCI bus id, whatever order CUDA lists the cards in (live FN: 83:00.0 first)
        const std::vector<std::string> cuda{"0000:83:00.0", "0000:04:00.0"};
        CHECK(pci_card_number(cuda[0], cuda) == 1);
        CHECK(pci_card_number(cuda[1], cuda) == 0);
        const std::vector<std::string> one{"0000:83:00.0"};
        CHECK(pci_card_number(one[0], one) == 0);
    }
    {   // the window holds the last one to two spans
        ExpertUseWindow w;
        CHECK(w.seconds(5) == 0 && w.uses().empty());
        w.add({1, 0}, 100);
        w.add({2, 0}, 110);
        CHECK((w.uses() == std::vector<uint32_t>{3, 0}) && w.seconds(110) == 10);
        w.add({0, 4}, 160);                      // a span passed: what came before stays one more
        CHECK((w.uses() == std::vector<uint32_t>{3, 4}) && w.seconds(160) == 60);
        w.add({5, 0}, 221);                      // and leaves with the next
        CHECK((w.uses() == std::vector<uint32_t>{5, 0}) && w.seconds(221) == 61);
    }
    {   // the line: five pairs, one of each home; heat on a log scale, 0 = unused
        ExpertMatrix m;
        m.layers = 1;
        m.experts = 5;
        m.home = {0, 1, 2, 3, 4};
        m.uses = {0, 1, 10, 100, 100};
        m.window_s = 61.4;
        CHECK(expert_matrix_json(m, 7) ==
              "{\"layers\":1,\"experts\":5,\"seq\":7,\"home\":\"AAECAwQ=\",\"heat\":\"AAGA//8=\","
              "\"counts\":{\"gpu0\":1,\"gpu1\":1,\"cpu\":1,\"cpu_cached\":1,\"disk\":1},\"window_s\":61}");
        m.uses = {0, 1, 0, 1, 0};
        CHECK(expert_matrix_json(m, 8).find("\"heat\":\"AP8A/wA=\"") != std::string::npos);
    }
    return failures == 0 ? 0 : 1;
}
