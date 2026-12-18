// text_test TEKKEN CASES: reads {"texts":[{text,ids}], "chats":[{request...,
// ids}]} made from mistral_common's answers.
#include "../text.hpp"

#include <cstdio>
#include <fstream>
#include <iterator>

#include "../third_party/inkling2/json.hpp"
using namespace gufo::models::nemochonk;
namespace json = nemochonk_text::json;
namespace ext = gufo::ext;
static std::vector<std::int32_t> Ids(const json::Value& v) {
  std::vector<std::int32_t> r;
  for (const auto& x : v.Find("ids")->items())
    r.push_back(std::stoi(x.str()));
  return r;
}
static int fails = 0;
static void Check(bool ok, const std::string& what) {
  if (!ok) {
    ++fails;
    std::printf("FAIL %s\n", what.substr(0, 200).c_str());
  }
}
int main(int, char** argv) {
  const Tokenizer tok(argv[1]);
  std::ifstream in(argv[2]);
  const std::string s{std::istreambuf_iterator<char>(in), {}};
  json::Value root;
  if (!json::Parse(s, &root))
    return 2;
  int n = 0;
  for (const auto& t : root.Find("texts")->items()) {
    std::vector<std::int32_t> ids;
    tok.Encode(t.Find("text")->str(), &ids);
    Check(ids == Ids(t), "text " + json::Dump(*t.Find("text")));
    ++n;
  }
  for (const auto& [name, c] : root.Find("chats")->members()) {
    const auto& q = *c.Find("request");
    ext::ChatRequest r;
    const auto str = [](const json::Value* v) {
      return v && v->IsString() ? v->str() : std::string();
    };
    for (const auto& x : q.Find("messages")->items()) {
      ext::ChatMessage m;
      const auto role = str(x.Find("role"));
      m.role = role == "system" ? ext::ChatRole::kSystem
               : role == "user" ? ext::ChatRole::kUser
               : role == "tool" ? ext::ChatRole::kTool
                                : ext::ChatRole::kAssistant;
      const auto* content = x.Find("content");
      if (content && content->IsArray()) {
        for (const auto& p : content->items())
          if (p.Find("thinking"))
            m.thought += str(p.Find("thinking"));
          else
            m.content += str(p.Find("text"));
      } else
        m.content = str(content);
      if (const auto* calls = x.Find("tool_calls"))
        for (const auto& k : calls->items()) {
          const auto& f = *k.Find("function");
          json::Value a;
          if (!json::Parse(str(f.Find("arguments")), &a))
            return 2;
          ext::ChatMessage::ToolCall t;
          t.name = str(f.Find("name"));
          for (const auto& [key, v] : a.members())
            t.arguments.push_back(
                {key, v.IsString() ? v.str() : json::Dump(v), v.IsString()});
          m.tool_calls.push_back(t);
        }
      r.messages.push_back(m);
    }
    if (const auto* tools = q.Find("tools"))
      for (const auto& t : tools->items()) {
        const auto& f = *t.Find("function");
        r.tools.push_back({str(f.Find("name")), str(f.Find("description")),
                           json::Dump(*f.Find("parameters")), ""});
      }
    const auto e = str(q.Find("reasoning_effort"));
    if (e == "low")
      r.reasoning.effort = gufo::ReasoningEffort::kLow;
    if (e == "max")
      r.reasoning.effort = gufo::ReasoningEffort::kMax;
    const auto ids = RenderChat(tok, r);
    Check(ids == Ids(c), "chat " + name);
    ++n;
    std::string spelled;
    for (const int i : ids)
      spelled += tok.Piece(i);
    if (name != "special") {
      Check(tok.EncodeRaw(spelled) == ids, "raw " + name);
      ++n;
    }
  }
  const auto d = MakeToolDialect();
  const auto scan = [&](std::string_view t, bool partial) {
    std::vector<ext::ScannedToolCall> c;
    std::vector<std::pair<std::size_t, std::size_t>> sp;
    d.scan_tool_calls(t, d.markers, &c, &sp, partial);
    return std::pair{c, sp};
  };
  {
    const auto [c, sp] = scan(
        "<[TOOL_CALLS]>a<[ARGS]>{\"x\": \"}\", \"n\": [1, "
        "2]}<[TOOL_CALLS]>b<[ARGS]>{}",
        false);
    Check(c.size() == 2 && c[0].valid && c[0].arguments.size() == 2 &&
              c[0].arguments[0].value == "}" &&
              c[0].arguments[1].value == "[1, 2]" &&
              !c[0].arguments[1].is_string && c[1].valid && c[1].complete &&
              sp.size() == 2,
          "two calls");
    ++n;
  }
  {
    const auto [c, sp] = scan("<[TOOL_CALLS]>a<[ARGS]>{\"x\": \"y", true);
    Check(c.size() == 1 && !c[0].complete && sp.empty(), "partial call");
    ++n;
  }
  {
    const auto [c, sp] = scan("<[TOOL_CALLS]>a<[ARGS]>{\"x\": ]", false);
    Check(c.empty() || !c[0].valid, "malformed call");
    ++n;
  }
  std::printf("%d checks, %d failed\n", n, fails);
  return fails != 0;
}
