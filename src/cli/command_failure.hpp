#pragma once

#include <cstdint>
#include <exception>
#include <iostream>
#include <string_view>

#include "src/cli/cli_host.hpp"

namespace gufo::cli {

inline constexpr std::string_view kUnknownFailure =
    "the command failed with an unknown exception";

inline std::string_view FailureMessage(const std::exception& error) {
  const char* what = error.what();
  return what != nullptr ? std::string_view(what) : kUnknownFailure;
}

// A one-shot command's shim is `noexcept`, so an exception a command throws as
// it leaves the shim aborts the process with a core dump instead of failing
// the command. Report it on stderr and exit 1, the way a command reports a
// model that fails to load. `serve` keeps terminating, which its process
// handlers report.
template<typename Run>
std::int32_t GuardedExit(const Run& run) noexcept {
  try {
    const std::int32_t code = run();
    FlushOutput();
    return code;
  } catch (const std::exception& error) {
    std::cerr << "Error: " << FailureMessage(error) << '\n';
  } catch (...) {
    std::cerr << "Error: " << kUnknownFailure << '\n';
  }
  FlushOutput();
  return 1;
}

}  // namespace gufo::cli
