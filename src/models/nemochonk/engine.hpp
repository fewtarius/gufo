// NemoChonk (Mistral 5 Nano) on one gfx1151 GPU: weights, sessions and forward
// passes. One engine per process; callers serialize calls.
#pragma once
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::models::nemochonk {

// Mixers: M gated DeltaProduct, * sparse MQA. Feed-forward: E latent mixture of
// experts, - dense.
inline constexpr std::string_view kLayerPattern =
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
inline constexpr int kMaxDrafts = 3;  // the depth the MTP layer was trained for
inline constexpr int kServeDrafts =
    2;  // fastest at 128-12000 tokens of context in the 2026-12-17 bench (3
        // drafts was 1-7% slower)

// NEMOCHONK_DENSE4: unset, empty or "0" keeps the 8-bit weights (default); "1"
// adds 4-bit copies for decode; "sim" puts the 4-bit values in every path, for
// quality checks. Anything else throws std::runtime_error.
inline int Dense4Mode(const char* value) {
  const std::string_view v = value ? value : "";
  if (v.empty() || v == "0")
    return 0;
  if (v == "1")
    return 1;
  if (v == "sim")
    return 2;
  throw std::runtime_error(
      "nemochonk: NEMOCHONK_DENSE4 must be 0, 1 or sim, not \"" +
      std::string(v) + "\"");
}

struct Session;
struct Memory {
  void* device;
  std::size_t bytes;
};

class Engine {
public:
  /// `path` is a safetensors checkpoint directory or a GGUF file; `mtp` is the
  /// MTP head's GGUF when `path` is a GGUF (empty for a directory, whose MTP
  /// layer is inside it).
  Engine(const std::string& path, int context, int chunk,
         const std::string& mtp = {});  // throws std::runtime_error
  ~Engine();
  Engine(const Engine&) = delete;

  int context() const;
  int chunk() const;
  int vocab() const;
  std::size_t weight_bytes() const;
  std::size_t scratch_bytes() const;
  std::size_t session_bytes() const;

  Session* Create();
  void Destroy(Session*);
  // Empties the session.
  void Reset(Session*) const;
  int Position(const Session*) const;

  // Appends up to chunk() tokens; returns the logits after the last one.
  // `each`, if given, gets every token's logits (tests).
  using Logits = std::vector<float>;
  void Append(Session*, std::span<const std::int32_t> tokens, Logits* logits,
              const std::function<void(int, const float*)>& each = {});
  // Drafts up to `drafts` tokens after `pending` and evaluates them all.
  // `logits` gets 1 + drafts rows; returns the drafts.
  std::vector<std::int32_t> Verify(Session*, std::int32_t pending, int drafts,
                                   Logits* logits);
  // Keeps `pending` and the first `accepted` drafts of the last Verify.
  void Commit(Session*, int accepted);

  // Prompt cache: arrays with one row of `bytes` per position, and the rest of
  // the state after `position` tokens, which is either the session's position
  // or, in an empty session, the one that Restore will set once everything is
  // loaded.
  std::vector<Memory> Rows(Session*) const;
  std::vector<Memory> StateAt(Session*, int position) const;
  void Restore(Session*, int position) const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::models::nemochonk
