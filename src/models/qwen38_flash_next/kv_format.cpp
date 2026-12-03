#include "src/models/qwen38_flash_next/kv_format.hpp"

#include <cstdlib>

namespace gufo::models::qwen38_flash_next {

KvFormat ParseKvFormat(const char* value) {
  if (value == nullptr || *value == '\0')
    return KvFormat::kF16;
  const std::string type(value);
  if (type == "f16")
    return KvFormat::kF16;
  if (type == "q8_0")
    return KvFormat::kQ8_0;
  throw std::invalid_argument(std::string(kKvCacheTypeEnv) +
                              " must be f16 or q8_0, got: " + type);
}

KvFormat KvFormatFromEnvironment() {
  return ParseKvFormat(std::getenv(kKvCacheTypeEnv));
}

}  // namespace gufo::models::qwen38_flash_next
