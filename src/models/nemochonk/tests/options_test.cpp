// options_test: NEMOCHONK_DENSE4 parsing. c++ -std=c++23 tests/options_test.cpp
// -o options_test && ./options_test
#include <cstdio>
#include <stdexcept>

#include "../engine.hpp"
using gufo::models::nemochonk::Dense4Mode;
int main() {
  int fails = 0;
  const auto want = [&](const char* v, int mode) {
    if (Dense4Mode(v) != mode) {
      ++fails;
      std::printf("FAIL %s\n", v ? v : "(unset)");
    }
  };
  want(nullptr, 0);
  want("", 0);
  want("0", 0);
  want("1", 1);
  want("sim", 2);
  for (const char* bad : {"2", "true", "SIM", " 1", "1 ", "on"})
    try {
      Dense4Mode(bad);
      ++fails;
      std::printf("FAIL accepted \"%s\"\n", bad);
    } catch (const std::runtime_error&) {
    }
  std::printf("%s\n", fails ? "options_test: FAILED" : "options_test: ok");
  return fails != 0;
}
