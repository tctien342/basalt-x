// include/basalt/model/live_setting.hpp - one setting the serving engine changes while it runs: the `SET` line
// (src/program/serve/settings.hpp).  A model names its own in ModelSession::live_settings.
#pragma once

#include <functional>
#include <string>
#include <vector>

namespace basalt::model {

struct LiveSetting {
    const char* key;      ///< the flag's name without the dashes
    const char* group;    ///< cpu, draft, thinking, prompt, cache, lora
    const char* label;
    const char* help;
    const char* unit = "";
    double min = 0, max = 0, step = 1;
    bool real = false;    ///< a fraction; else a whole number
    std::function<double()> get{};
    /// Between two windows, on the engine thread, the value already checked against the range: empty, or why it is refused
    /// (a refused value changes nothing).
    std::function<std::string(double)> set{};
    std::vector<double> choices{};          ///< not empty: these values only (min, max and step unused)
    std::function<std::string()> note{};    ///< said beside the value (a budget's use)
    std::string fact{};                     ///< not empty: the server is told the value as this INFO fact whenever it is set
    double def = 0;                         ///< the value the engine started with (filled by the table)
};

}  // namespace basalt::model
