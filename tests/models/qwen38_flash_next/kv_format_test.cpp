// The K/V format selection: what the operator variable may say, what it
// defaults to, and the row size each format declares.
#include "src/families/qwen/qwen4exp_model/kv_format.hpp"

#include <iostream>
#include <stdexcept>
#include <string>

#include "src/platform/os/env.hpp"

namespace qfn = gufo::models::qwen4exp;

namespace {

void Require(bool condition, const char* message) {
  if (!condition)
    throw std::runtime_error(message);
}

// The geometry the loader accepts: 2 key-value heads of 256 values.
constexpr std::uint32_t kRowElements = 512;

void CheckSelection() {
  Require(qfn::ParseKvFormat(nullptr) == qfn::KvFormat::kF16,
          "an absent value must select f16");
  Require(qfn::ParseKvFormat("") == qfn::KvFormat::kF16,
          "an empty value must select f16");
  Require(qfn::ParseKvFormat("f16") == qfn::KvFormat::kF16,
          "f16 must select f16");
  Require(qfn::ParseKvFormat("q8_0") == qfn::KvFormat::kQ8_0,
          "q8_0 must select the packed format");
}

void CheckRefusal() {
  for (const char* value : {"q4_0", "Q8_0", "f32", " q8_0"}) {
    try {
      if (qfn::ParseKvFormat(value) == qfn::KvFormat::kQ8_0) {
        throw std::runtime_error(std::string("packed ") + value);
      }
    } catch (const std::invalid_argument& e) {
      const std::string message(e.what());
      Require(message.find(qfn::kKvCacheTypeEnv) != std::string::npos,
              "the refusal must name the variable");
      Require(message.find(value) != std::string::npos,
              "the refusal must quote the value");
      continue;
    }
    throw std::runtime_error(std::string("accepted ") + value);
  }
}

void CheckRowBytes() {
  // 34 bytes per 32 values when packed; two bytes per value otherwise.
  Require(qfn::KvRowBytes(kRowElements, qfn::KvFormat::kF16) == 1024,
          "an f16 row of 512 values is 1024 bytes");
  Require(qfn::KvRowBytes(kRowElements, qfn::KvFormat::kQ8_0) == 544,
          "a q8_0 row of 512 values is 544 bytes");
  try {
    // The call must throw; assigning keeps the return value used if it does
    // not, so the check below reports the failure.
    const std::size_t packed = qfn::KvRowBytes(48, qfn::KvFormat::kQ8_0);
    (void)packed;
  } catch (const std::invalid_argument&) {
    Require(qfn::KvRowBytes(48, qfn::KvFormat::kF16) == 96,
            "an f16 row has no block constraint");
    return;
  }
  throw std::runtime_error("a packed row of 48 values must be refused");
}

void CheckNames() {
  Require(std::string(qfn::KvFormatName(qfn::KvFormat::kF16)) == "f16",
          "f16 must be spelled f16");
  Require(std::string(qfn::KvFormatName(qfn::KvFormat::kQ8_0)) == "q8_0",
          "q8_0 must be spelled q8_0");
  Require(!qfn::KvFormatIsPacked(qfn::KvFormat::kF16),
          "f16 rows are not packed");
  Require(qfn::KvFormatIsPacked(qfn::KvFormat::kQ8_0), "q8_0 rows are packed");
}

void CheckEnvironment() {
  Require(gufo::platform::SetEnv(qfn::kKvCacheTypeEnv, "q8_0"),
          "setenv failed");
  Require(qfn::KvFormatFromEnvironment() == qfn::KvFormat::kQ8_0,
          "the variable must select q8_0");
  Require(gufo::platform::SetEnv(qfn::kKvCacheTypeEnv, "f16"), "setenv failed");
  Require(qfn::KvFormatFromEnvironment() == qfn::KvFormat::kF16,
          "the variable must select f16");
  Require(gufo::platform::UnsetEnv(qfn::kKvCacheTypeEnv), "unsetenv failed");
  Require(qfn::KvFormatFromEnvironment() == qfn::KvFormat::kF16,
          "an unset variable must select f16");
}

}  // namespace

int main() {
  CheckSelection();
  CheckRefusal();
  CheckRowBytes();
  CheckNames();
  CheckEnvironment();
  std::cout << "Flash-Next K/V format checks passed.\n";
}
