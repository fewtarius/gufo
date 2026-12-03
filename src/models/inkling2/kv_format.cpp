#include "src/models/inkling2/kv_format.hpp"

#include <cstdlib>
#include <stdexcept>
#include <string>

namespace gufo::models::inkling2 {

KvCacheType ParseKvCacheType(const char* value) {
  if (value == nullptr || *value == '\0')
    return KvCacheType::kF16;
  const std::string type(value);
  if (type == "f16")
    return KvCacheType::kF16;
  if (type == "q8_0")
    return KvCacheType::kQ8_0;
  throw std::invalid_argument(std::string(kKvCacheTypeEnv) +
                              " must be f16 or q8_0, got: " + type);
}

}  // namespace gufo::models::inkling2
