#include "text.hpp"

#include <algorithm>
#include <fstream>
#include <iterator>
#include <queue>
#include <stdexcept>

#include "third_party/inkling2/json.hpp"
#include "third_party/inkling2/pretokenizer.hpp"

namespace gufo::models::nemochonk {
namespace json = ::nemochonk_text::json;
namespace {

std::string Base64(std::string_view s) {
  std::string out;
  std::uint32_t acc = 0;
  int bits = 0;
  for (const char c : s) {
    const int v = c >= 'A' && c <= 'Z'   ? c - 'A'
                  : c >= 'a' && c <= 'z' ? c - 'a' + 26
                  : c >= '0' && c <= '9' ? c - '0' + 52
                  : c == '+'             ? 62
                  : c == '/'             ? 63
                                         : -1;
    if (v < 0)
      break;
    acc = acc << 6 | v;
    if ((bits += 6) >= 8) {
      bits -= 8;
      out.push_back(static_cast<char>(acc >> bits & 0xff));
    }
  }
  return out;
}

json::Value ParseJson(const std::string& text, const char* what) {
  json::Value v;
  std::string error;
  if (!json::Parse(text, &v, &error))
    throw std::invalid_argument(std::string("nemochonk: ") + what +
                                " is not JSON: " + error);
  return v;
}

}  // namespace

Tokenizer::Tokenizer(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  const std::string text{std::istreambuf_iterator<char>(in), {}};
  json::Value root;
  std::string error;
  if (!in || !json::Parse(text, &root, &error))
    throw std::runtime_error("nemochonk: cannot read " + path + " " + error);
  const auto *config = root.Find("config"), *vocab = root.Find("vocab"),
             *special = root.Find("special_tokens");
  const auto number = [](const json::Value* v, const char* k) -> std::size_t {
    const auto* x = v ? v->Find(k) : nullptr;
    if (!x)
      throw std::runtime_error(std::string("nemochonk: tokenizer lacks ") + k);
    return std::stoul(x->str());
  };
  const std::size_t n = number(config, "default_vocab_size");
  specials_ = number(config, "default_num_special_tokens");
  if (!vocab || !special || vocab->items().size() + specials_ < n ||
      special->items().size() > static_cast<std::size_t>(specials_))
    throw std::runtime_error("nemochonk: unexpected tokenizer layout");
  pieces_.resize(n);
  for (const auto& t : special->items())
    pieces_.at(number(&t, "rank")) = t.Find("token_str")->str();
  for (std::size_t i = 0; i + specials_ < n; ++i) {
    const auto& t = vocab->items()[i];
    if (number(&t, "rank") != i)
      throw std::runtime_error("nemochonk: tokenizer ranks are out of order");
    pieces_[i + specials_] = Base64(t.Find("token_bytes")->str());
  }
  ids_.reserve(n * 2);
  for (std::int32_t i = 0; i < static_cast<std::int32_t>(n); ++i)
    if (!pieces_[i].empty()) {
      (i < specials_ ? special_ids_ : ids_).emplace(pieces_[i], i);
      if (i < specials_)
        longest_special_ = std::max(longest_special_, pieces_[i].size());
    }
  for (int b = 0; b < 256; ++b) {
    const char c = static_cast<char>(b);
    if (!ids_.contains(std::string_view(&c, 1)))
      throw std::runtime_error("nemochonk: tokenizer lacks a byte");
  }
}

void Tokenizer::Encode(std::string_view text,
                       std::vector<std::int32_t>* out) const {
  std::vector<std::pair<std::uint32_t, std::uint32_t>> pieces;
  ::nemochonk_text::SplitPieces(text, &pieces);
  struct Part {
    std::int32_t prev, next;
    std::uint32_t begin, end;
  };
  std::vector<Part> parts;
  struct Pair {
    std::int32_t id, left;
    std::uint32_t begin, end;
    bool operator>(const Pair& o) const {
      return id != o.id ? id > o.id : left > o.left;
    }
  };
  for (const auto& [b, e] : pieces) {
    const auto piece = text.substr(b, e - b);
    if (const auto it = ids_.find(piece); it != ids_.end()) {
      out->push_back(it->second);
      continue;
    }
    // Merge the adjacent pair whose joined bytes have the lowest rank until
    // none is a token.
    const int n = piece.size();
    parts.resize(n);
    for (int i = 0; i < n; ++i)
      parts[i] = {i - 1, i + 1 < n ? i + 1 : -1, static_cast<std::uint32_t>(i),
                  static_cast<std::uint32_t>(i + 1)};
    std::priority_queue<Pair, std::vector<Pair>, std::greater<>> heap;
    const auto push = [&](int l) {
      if (l < 0 || parts[l].next < 0)
        return;
      const auto a = parts[l].begin, z = parts[parts[l].next].end;
      if (const auto it = ids_.find(piece.substr(a, z - a)); it != ids_.end())
        heap.push({it->second, l, a, z});
    };
    for (int i = 0; i < n; ++i)
      push(i);
    while (!heap.empty()) {
      const auto c = heap.top();
      heap.pop();
      auto& l = parts[c.left];
      if (l.end <= l.begin || l.next < 0 || parts[l.next].end != c.end)
        continue;  // stale
      auto& r = parts[l.next];
      l.end = r.end;
      r.end = r.begin;
      l.next = r.next;
      if (l.next >= 0)
        parts[l.next].prev = c.left;
      push(l.prev);
      push(c.left);
    }
    for (int i = 0; i >= 0; i = parts[i].next)
      out->push_back(
          ids_.at(piece.substr(parts[i].begin, parts[i].end - parts[i].begin)));
  }
}

namespace {

// The code point of the UTF-8 sequence at *at.
std::uint32_t NextUtf8(std::string_view s, std::size_t* at) {
  const auto c = static_cast<std::uint8_t>(s[*at]);
  std::uint32_t cp = c;
  std::size_t extra = 0;
  if (c >= 0xf0) {
    cp = c & 0x07u;
    extra = 3;
  } else if (c >= 0xe0) {
    cp = c & 0x0fu;
    extra = 2;
  } else if (c >= 0xc0) {
    cp = c & 0x1fu;
    extra = 1;
  }
  for (std::size_t k = 1; k <= extra && *at + k < s.size(); ++k)
    cp = cp << 6 | (static_cast<std::uint8_t>(s[*at + k]) & 0x3fu);
  *at += extra + 1;
  return cp;
}

// GPT-2's byte-to-unicode table inverted: the code point its vocabulary
// spells, back to the byte. bytes_to_unicode() keeps the printable Latin-1
// range and gives every other byte the next code point from 256 up.
const std::unordered_map<std::uint32_t, std::uint8_t>& Gpt2Bytes() {
  static const auto table = [] {
    std::unordered_map<std::uint32_t, std::uint8_t> out;
    const auto printable = [](int b) {
      return (b >= '!' && b <= '~') || (b >= 0xa1 && b <= 0xac) ||
             (b >= 0xae && b <= 0xff);
    };
    std::uint32_t next = 256;
    for (int b = 0; b < 256; ++b)
      out.emplace(printable(b) ? static_cast<std::uint32_t>(b) : next++,
                  static_cast<std::uint8_t>(b));
    return out;
  }();
  return table;
}

}  // namespace

Tokenizer Tokenizer::FromGguf(const core::GgufReader& reader) {
  const auto* tokens = reader.FindMetadata("tokenizer.ggml.tokens");
  const auto* token_type = reader.FindMetadata("tokenizer.ggml.token_type");
  if (tokens == nullptr || tokens->type != core::GgufValueType::kArray)
    throw std::runtime_error(
        "nemochonk: the GGUF has no tokenizer.ggml.tokens");
  const auto* list = std::get_if<std::vector<std::string_view>>(&tokens->value);
  if (list == nullptr || list->empty())
    throw std::runtime_error("nemochonk: the GGUF tokenizer has no tokens");
  const std::vector<std::int64_t>* types = nullptr;
  if (token_type != nullptr && token_type->type == core::GgufValueType::kArray)
    types = std::get_if<std::vector<std::int64_t>>(&token_type->value);
  if (types == nullptr || types->size() != list->size())
    throw std::runtime_error(
        "nemochonk: the GGUF has no token type for every token");
  const auto n = static_cast<std::int32_t>(list->size());
  // CONTROL tokens lead the vocabulary; the rest are the pieces.
  std::int32_t specials = 0;
  while (specials < n && (*types)[specials] == 3)
    ++specials;
  if (specials == 0)
    throw std::runtime_error(
        "nemochonk: the GGUF tokenizer has no control "
        "tokens");
  Tokenizer t;
  t.pieces_.resize(n);
  t.specials_ = specials;
  const auto& decoder = Gpt2Bytes();
  for (std::int32_t i = 0; i < n; ++i) {
    const std::string_view text = (*list)[i];
    std::string& piece = t.pieces_[i];
    if (i < specials) {
      piece.assign(text);
      continue;
    }
    piece.reserve(text.size());
    for (std::size_t at = 0; at < text.size();) {
      const std::uint32_t cp = NextUtf8(text, &at);
      const auto it = decoder.find(cp);
      if (it == decoder.end())
        throw std::runtime_error("nemochonk: token " + std::to_string(i) +
                                 " has a character the vocabulary spelling "
                                 "does not use");
      piece.push_back(static_cast<char>(it->second));
    }
  }
  t.ids_.reserve(static_cast<std::size_t>(n) * 2);
  for (std::int32_t i = 0; i < n; ++i) {
    if (t.pieces_[i].empty())
      continue;
    (i < specials ? t.special_ids_ : t.ids_).emplace(t.pieces_[i], i);
    if (i < specials)
      t.longest_special_ = std::max(t.longest_special_, t.pieces_[i].size());
  }
  for (int b = 0; b < 256; ++b) {
    const char c = static_cast<char>(b);
    if (!t.ids_.contains(std::string_view(&c, 1)))
      throw std::runtime_error("nemochonk: tokenizer lacks a byte");
  }
  return t;
}

std::vector<std::int32_t> Tokenizer::EncodeRaw(std::string_view text) const {
  std::vector<std::int32_t> out;
  std::size_t from = 0;
  for (std::size_t i = 0; i < text.size();) {
    std::size_t n = 0;
    std::int32_t id = 0;
    if (text[i] == '[' || text[i] == '<')
      for (n = std::min(longest_special_, text.size() - i); n; --n)
        if (const auto it = special_ids_.find(text.substr(i, n));
            it != special_ids_.end()) {
          id = it->second;
          break;
        }
    if (!n) {
      ++i;
      continue;
    }
    if (i > from)
      Encode(text.substr(from, i - from), &out);
    out.push_back(id);
    from = i += n;
  }
  if (from < text.size())
    Encode(text.substr(from), &out);
  return out;
}

std::vector<std::int32_t> RenderChat(const Tokenizer& tok,
                                     const ext::ChatRequest& request) {
  std::vector<std::int32_t> out{kBos};
  const auto& m = request.messages;
  std::size_t i = 0;
  const auto text = [&](std::string_view s) { tok.Encode(s, &out); };
  const auto block = [&](Token open, std::string_view s, Token close) {
    out.push_back(open);
    text(s);
    out.push_back(close);
  };
  const auto system = [](const ext::ChatMessage& x) {
    return x.role == ext::ChatRole::kSystem ||
           x.role == ext::ChatRole::kDeveloper;
  };
  // Consecutive messages of one role are one message.
  const auto joined = [&](auto same) {
    std::string s = m[i++].content;
    while (i < m.size() && same(m[i]))
      s += "\n\n" + m[i++].content;
    return s;
  };
  if (i < m.size() && system(m[i]))
    block(kSystem, joined(system), kSystemEnd);
  if (!request.tools.empty() &&
      request.tool_choice != ext::ChatRequest::ToolChoice::kNone) {
    auto list = json::Value::Array();
    for (const auto& t : request.tools) {
      auto f = json::Value::Object();
      f.Set("name", json::Value::String(t.name));
      f.Set("description", json::Value::String(t.description));
      f.Set("parameters",
            ParseJson(t.parameters_json, "a tool's parameter schema"));
      auto entry = json::Value::Object();
      entry.Set("type", json::Value::String("function"));
      entry.Set("function", std::move(f));
      list.Push(std::move(entry));
    }
    block(kTools, json::Dump(list), kToolsEnd);
  }
  // The model always may think; it knows three efforts. A request that turns
  // reasoning off gets the lowest (low); one that says nothing gets the model
  // card's default (high).
  const auto& r = request.reasoning;
  const char* effort = "high";
  if (r.enabled == false)
    effort = "low";
  else if (r.effort)
    switch (*r.effort) {
      case ReasoningEffort::kMinimal:
      case ReasoningEffort::kLow:
        effort = "low";
        break;
      case ReasoningEffort::kXHigh:
      case ReasoningEffort::kMax:
        effort = "max";
        break;
      default:
        break;
    }
  block(kSettings, std::string("{\"reasoning_effort\": \"") + effort + "\"}",
        kSettingsEnd);
  while (i < m.size()) {
    const auto& x = m[i];
    if (x.role == ext::ChatRole::kUser) {
      block(kInst, joined([](const auto& y) {
              return y.role == ext::ChatRole::kUser;
            }),
            kInstEnd);
      continue;
    }
    if (x.role == ext::ChatRole::kTool) {
      block(kResults, x.content, kResultsEnd);
      ++i;
      continue;
    }
    if (system(x))
      throw std::invalid_argument(
          "NemoChonk takes system messages only at the start of a "
          "conversation");
    if (!x.thought.empty())
      block(kThink, x.thought, kThinkEnd);
    text(x.content);
    for (const auto& c : x.tool_calls) {
      out.push_back(kCalls);
      text(c.name);
      out.push_back(kArgs);
      if (c.partial_arguments) {
        text(*c.partial_arguments);
        continue;
      }
      auto args = json::Value::Object();
      for (const auto& a : c.arguments)
        args.Set(a.name, a.is_string
                             ? json::Value::String(a.value)
                             : ParseJson(a.value, "a tool call's argument"));
      text(json::Dump(args));
    }
    out.push_back(kEos);
    ++i;
  }
  return out;
}

namespace {

// The end of the JSON value that starts at `i`, or npos if the text ends first.
// Only brackets and strings are checked.
std::size_t JsonEnd(std::string_view s, std::size_t i) {
  int depth = 0;
  bool quoted = false;
  for (; i < s.size(); ++i) {
    const char c = s[i];
    if (quoted) {
      if (c == '\\')
        ++i;
      else if (c == '"')
        quoted = false;
      continue;
    }
    if (c == '"')
      quoted = true;
    else if (c == '{' || c == '[')
      ++depth;
    else if ((c == '}' || c == ']') && --depth <= 0)
      return i + 1;
  }
  return std::string_view::npos;
}

// kCallOpen NAME kCallArgs {...}, repeated.
void ScanCalls(std::string_view text, std::span<const std::string_view>,
               std::vector<ext::ScannedToolCall>* calls,
               std::vector<std::pair<std::size_t, std::size_t>>* spans,
               bool partial) {
  for (std::size_t at = 0;
       (at = text.find(kCallOpen, at)) != std::string_view::npos;) {
    const std::size_t name = at + kCallOpen.size(),
                      sep = text.find(kCallArgs, name),
                      next = text.find(kCallOpen, name);
    if (sep == std::string_view::npos || next < sep) {
      if (next == std::string_view::npos)
        return;
      at = next;
      continue;
    }
    ext::ScannedToolCall call;
    call.name = std::string(text.substr(name, sep - name));
    std::size_t from = sep + kCallArgs.size();
    while (from < text.size() && (text[from] == ' ' || text[from] == '\n'))
      ++from;
    const std::size_t end = from < text.size() && text[from] == '{'
                                ? JsonEnd(text, from)
                                : std::string_view::npos;
    if (end == std::string_view::npos) {
      if (partial && (from >= text.size() || text[from] == '{'))
        calls->push_back(std::move(
            call));  // unfinished; its arguments are streamed when it closes
      else if (from < text.size() && text[from] != '{') {
        call.complete = true;
        calls->push_back(std::move(call));
        spans->emplace_back(
            at, next == std::string_view::npos ? text.size() : next);
      }
      if (next == std::string_view::npos)
        return;
      at = next;
      continue;
    }
    json::Value args;
    call.complete = true;
    call.valid =
        json::Parse(text.substr(from, end - from), &args) && args.IsObject();
    if (call.valid)
      for (const auto& [k, v] : args.members())
        call.arguments.push_back(
            {k, v.IsString() ? v.str() : json::Dump(v), v.IsString()});
    calls->push_back(std::move(call));
    spans->emplace_back(at, end);
    at = end;
  }
}

}  // namespace

ext::ToolDialect MakeToolDialect() {
  ext::ToolDialect d;
  d.id = kDialectId;
  d.markers = {kCallOpen};
  d.reasoning_markers = {kCallOpen};
  d.scan_tool_calls = &ScanCalls;
  auto& s = d.syntax.emplace();
  s.open = kCallOpen;
  s.name_suffix = kCallArgs;
  s.name_delimiters = "<";
  s.reasoning_header = true;
  return d;
}

}  // namespace gufo::models::nemochonk
