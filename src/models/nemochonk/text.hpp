// NemoChonk's text front end: the tekken tokenizer, the V15 chat format and the
// tool-call dialect.
#pragma once
#include <cstdint>
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/text.hpp>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace gufo::models::nemochonk {

// Control tokens of the chat format.
enum Token : std::int32_t {
  kBos = 1,
  kEos = 2,
  kInst = 3,
  kInstEnd = 4,
  kTools = 5,
  kToolsEnd = 6,
  kResults = 7,
  kResultsEnd = 8,
  kCalls = 9,
  kSystem = 17,
  kSystemEnd = 18,
  kArgs = 32,
  kThink = 34,
  kThinkEnd = 35,
  kSettings = 36,
  kSettingsEnd = 37,
};
// gufo's tool markers must contain '<', so the two control tokens of a call are
// streamed under other names.
inline constexpr std::string_view kCallOpen = "<[TOOL_CALLS]>",
                                  kCallArgs = "<[ARGS]>",
                                  kThinkOpen = "[THINK]",
                                  kThinkClose = "[/THINK]";
inline constexpr std::string_view kDialectId = "nemochonk";

class Tokenizer {
public:
  explicit Tokenizer(
      const std::string& tekken_json);  // throws std::runtime_error
  /// The tokenizer of a GGUF: `tokenizer.ggml.tokens` and
  /// `tokenizer.ggml.token_type`, whose regular pieces are spelled as GPT-2's
  /// byte table writes them. Throws std::runtime_error.
  [[nodiscard]] static Tokenizer FromGguf(const core::GgufReader& reader);
  // Plain text: spellings of control tokens stay text.
  void Encode(std::string_view text, std::vector<std::int32_t>* out) const;
  // Raw prompts: spellings of control tokens become those tokens.
  std::vector<std::int32_t> EncodeRaw(std::string_view text) const;
  std::string_view Piece(std::int32_t id) const { return pieces_.at(id); }
  std::size_t size() const { return pieces_.size(); }
  bool IsSpecial(std::int32_t id) const { return id < specials_; }

private:
  Tokenizer() = default;
  std::vector<std::string> pieces_;
  std::unordered_map<std::string_view, std::int32_t> ids_;
  std::unordered_map<std::string_view, std::int32_t> special_ids_;
  std::int32_t specials_{0};
  std::size_t longest_special_{0};
};

// The prompt of a chat request. Throws std::invalid_argument for one the format
// has no place for.
std::vector<std::int32_t> RenderChat(const Tokenizer& tokenizer,
                                     const ext::ChatRequest& request);
ext::ToolDialect MakeToolDialect();

}  // namespace gufo::models::nemochonk
