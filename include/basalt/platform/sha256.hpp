// include/basalt/platform/sha256.hpp - SHA-256, for names made of content (a benchmark run's id, a knowledge pack's digest).
#pragma once

#include <string>
#include <string_view>

namespace basalt::platform {

/// The lowercase hex SHA-256 of `data`.
std::string sha256_hex(std::string_view data);

}  // namespace basalt::platform
